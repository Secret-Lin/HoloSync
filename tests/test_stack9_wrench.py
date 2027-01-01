"""Local scripted peers only. No guest, sensors or controller connections."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync.rizon_stack9_motion import build_transfer
from holosync.spatial import RigidTransform
from holosync.stack9_wrench import WrenchLog
from tools.rizon_keyboard import KeyboardTrial
from tools.rizon_stack9_session import BatchStackOperator, execute_stack_batch
from tools.rizon_three_pick import run_home_stage, STACK9_HOME_FEATURE
from tests.test_rizon_stack9_transfer import example


def measurement(index, *, phase="before_exchange", force=1., torque=.2):
    return dict(sample_id=index, seq=0 if phase=="warmup" else 1, stage="active", read_phase=phase,
                guest_ns=1123456000+index, guest_unix_ns=1797225002388000000+index,
                ext_wrench_base_N_Nm=[force, 0, 0, 0, torque, 0], ext_wrench_tcp_N_Nm=None,
                force_N=force, torque_Nm=torque, force_limit_hit=force>=10, torque_limit_hit=torque>=1.5)


def trigger(row):
    data = dict(row)
    data.update(event="WRENCH_LIMIT", reason="wrench_limit", capture_phase="before_stop",
                guard=dict(operational=True), status=dict(operational=True, busy=False),
                trigger_feedback=dict(ext_wrench_base_N_Nm=data.pop("ext_wrench_base_N_Nm"),
                                      ext_wrench_tcp_N_Nm=data.pop("ext_wrench_tcp_N_Nm"), q_rad=[.1]*7),
                feedback=dict(ext_wrench_base_N_Nm=[0.]*6), force_limit_N=10., torque_limit_Nm=1.5)
    return data


def wire(row):
    return "PK WRENCH " + json.dumps(row)


class Stack9WrenchTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.terminal = self.enterContext(redirect_stdout(StringIO()))

    def mock_peer(self, module, script):
        self.enterContext(patch(module+".console_keys", return_value=nullcontext(lambda:"")))
        self.enterContext(patch(module+".guest_address", return_value="offline"))
        self.enterContext(patch(module+".ssh_command", return_value=[sys.executable, "-c", script]))

    def test_home_heartbeat_unaffected_by_warmup_and_terminal_wrench(self):
        bad = measurement(3,phase="after_exchange",force=10.)
        rows = [measurement(1, phase="warmup"),measurement(2),bad]
        lines = [wire(rows[0]),"PK READY HOME_V2","PK FEATURE "+STACK9_HOME_FEATURE,
                 "PK HOME_TCP .65,0,.16,0,0,0,1",wire(rows[1]),"PK STATE 1 IDLE .51 0 -.07 0 0 0 1 "
                 "JQ 1123456002 0 -.7 0 1.4 0 .6 .8 .51 0 .13 0 0 0 1"]
        # Only the state earns a reply. Include the failing sample after STOP.
        tail = [wire(bad),"PK STOP_UNCONFIRMED","PK TRACE "+json.dumps(trigger(bad))]
        script = ("print("+repr("\n".join(lines))+",flush=True); assert input()=='PONG 1'; "
                  "print('PK ERROR wrench_limit',flush=True); assert input()=='STOP'; "
                  "print("+repr("\n".join(tail))+"); raise SystemExit(3)")
        self.mock_peer("tools.rizon_three_pick",script)
        ref = dict(position_in_flange=(0.,0.,.2), rotation_in_flange=(0.,0.,0.,1.))
        home = RigidTransform((.65,0.,.16))
        with patch("tools.rizon_inward.station", return_value=(ref,home)):
            result = run_home_stage(self.folder/"home",stack9_home=home)
        saved = json.loads((self.folder/"home/result.json").read_text(encoding="utf8"))
        self.assertEqual(result, saved)
        self.assertEqual(result["status"],"STOP_UNCONFIRMED")
        self.assertEqual(result["stop_reason"],"PK ERROR wrench_limit")
        self.assertFalse(result["stack9_authorized"])
        self.assertEqual(result["controller_status_before_stop"]["sample_id"],3)
        self.assertEqual(result["wrench_log"]["samples"],3)
        self.assertEqual(result["wrench_log"]["dropped"],0)
        self.assertIn("force limit", self.terminal.getvalue())
        self.assertNotIn("PK WRENCH", self.terminal.getvalue())
        actual = [json.loads(line) for line in (self.folder/"home/wrench.jsonl").read_text().splitlines()]
        self.assertEqual(len(actual),3)
        for got,expected in zip(actual,rows):
            self.assertGreater(got.pop("host_receive_perf_s"),0)
            self.assertEqual(got,expected)

    def test_batch_preserves_limiting_torque_not_later_read_or_malformed_duplicate(self):
        cfg = dict(robot={"configured_tcp":dict(robot_serial="Rizon 4-EXAMPLE", position_mm=[0,0,200],
                                               rotation_xyzw=[0,0,0,1])})
        transfer = build_transfer(*example(1))
        op = BatchStackOperator(KeyboardTrial(cfg["robot"]["configured_tcp"]),transfer,lambda:True,
                                lambda _:None,lambda _:None,advance=lambda:None)
        op.part_number,op.next_index,op.pending,op.expected = 3,4,15673,"STACK_DOWN"
        op.seq,op.trial.phase,op.completed = 15838,"TRANSFER", ["POWER","OPEN"]
        hit = measurement(3, torque=1.5)
        hit["ext_wrench_tcp_N_Nm"] = [1.,0,0,.1,.2,.3]
        event = trigger(hit)
        lines = [wire(measurement(1)),"PK WRENCH {",wire(hit),"PK ERROR wrench_limit",
                 "PK TRACE "+json.dumps(dict(event,trigger_feedback=None)),
                 "PK TRACE "+json.dumps(event),
                 "PK TRACE "+json.dumps(dict(event,sample_id=999)), "PK STOP_CONFIRMED"]
        self.mock_peer("tools.rizon_stack9_session","print("+repr("\n".join(lines))+"); raise SystemExit(2)")
        with patch("tools.rizon_stack9_session.station_edit", return_value=nullcontext()), \
                patch("tools.rizon_stack9_session.read_json", return_value=cfg), \
                patch("tools.rizon_stack9_session.BatchStackOperator", return_value=op):
            result = execute_stack_batch(transfer, verify_scene=lambda:True, advance=lambda:None, folder=self.folder)
        self.assertEqual(result["status"],"STOP_CONFIRMED")
        saved = json.loads((self.folder/"motion-result.json").read_text(encoding="utf8"))
        snapshot = saved["controller_status_before_stop"]
        self.assertEqual(snapshot["sample_id"],3)
        self.assertEqual(snapshot["trigger_feedback"],event["trigger_feedback"])
        self.assertEqual(snapshot["feedback"],event["feedback"])
        self.assertEqual(snapshot["host_context"]["action_name"],"down_to_source")
        self.assertEqual(snapshot["host_context"]["transfer_number"],3)
        self.assertEqual(snapshot["host_context"]["last_acknowledged_jaw_command"],"OPEN")
        log = saved["wrench_log"]
        self.assertEqual((log["received"],log["samples"],log["errors"],log["dropped"],log["missing_ids"]),(3,2,1,1,1))
        self.assertEqual(Path(log["path"]), self.folder/"motion-wrench.jsonl")
        self.assertIn("torque limit", self.terminal.getvalue())
        self.assertNotIn("PK WRENCH", (self.folder/"motion-console.log").read_text(encoding="utf8"))

    def test_invalid_measurements_do_not_poison_subsequent_rows(self):
        log = WrenchLog(self.folder/"invalid.jsonl")
        for bad in (dict(sample_id=True),dict(ext_wrench_base_N_Nm=[1.,2.,3.]),
                    dict(ext_wrench_tcp_N_Nm=[float("nan")]*6),dict(force_N=float("inf"))):
            log.submit(1.,json.dumps({**measurement(1),**bad}).encode())
        log.submit(2.,json.dumps(measurement(1)).encode())
        log.submit(3.,json.dumps(measurement(1)).encode())
        log.submit(4.,json.dumps(measurement(2)).encode())
        summary = log.close()
        self.assertEqual((summary["samples"],summary["dropped"],summary["missing_ids"]),(2,5,0))

    def test_writer_failure_and_bounded_backlog_are_reported(self):
        target = self.folder/"locked.jsonl"
        target.write_text("existing")
        log = WrenchLog(target,capacity=1)
        for i in range(4):
            log.submit(1.,json.dumps(measurement(i+1)).encode())
        summary = log.close()
        self.assertEqual((summary["errors"],summary["queue_overflow"],summary["dropped"]), (1,3,4))
        self.assertEqual(target.read_text(),"existing")
