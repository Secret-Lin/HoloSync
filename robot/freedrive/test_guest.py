"""Python 3.8+ integration tests for the *offline* Linux FreeDrive fixture only.

Run from the directory containing the compiled ./freedrive_fixture. No network
addresses, live executable, SSH session, or RDK client are used by this test.
"""

import queue
import re
import signal
import subprocess
import threading
import time
import unittest


class GuestTest(unittest.TestCase):
    def session(self, scene="normal", action="stop", enable=False, calibrate=False,
                io_mode=None, commands=(), before_start=False):
        cmd = ["./freedrive_fixture", scene]
        if io_mode:
            cmd.append(io_mode)
        pending = iter(commands)
        if calibrate:
            cmd.append("--calibrate")
        if enable:
            cmd.append("--enable")
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        )
        output = queue.Queue()

        def read_lines():
            try:
                for line in proc.stdout:
                    output.put(line.rstrip("\r\n"))
            finally:
                output.put(None)

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        log = []
        ready = started = active = False
        deadline = time.monotonic() + 12
        active_at = None
        captured = 0

        def reply(message):
            try:
                proc.stdin.write(message + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                # The fixture may already have exited after an injected fault.
                pass

        try:
            while True:
                try:
                    line = output.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    self.fail("Fixture did not exit: " + repr(log))
                if line is None:
                    break
                log.append(line)
                if line == "FD READY":
                    self.assertFalse(ready, log)
                    ready = True
                ping = re.fullmatch(r"FD PING ([0-9]+)", line)
                if ping:
                    self.assertTrue(ready, log)
                    if before_start:
                        reply("DO9 " + ping[1] + " 1")
                        before_start = False
                    elif not started:
                        reply("START " + ping[1])
                        started = True
                    elif active and action == "io":
                        reply(next(pending, "STOP").format(n=ping[1]))
                    elif not active or action == "observe" or (action == "capture" and captured < 3):
                        reply("PONG " + ping[1])
                if line.startswith("FD FLANGE ") or line == "FD INVALID_FLANGE":
                    self.assertTrue(active and calibrate, log)
                    captured += 1
                    if action == "capture" and captured == 3:
                        reply("STOP")
                if line == "FD ACTIVE":
                    self.assertTrue(started, log)
                    self.assertFalse(active, log)
                    active = True
                    active_at = time.monotonic()
                    if action == "stop":
                        reply("STOP")
                    elif action == "eof":
                        proc.stdin.close()
                    elif action == "sigint":
                        proc.send_signal(signal.SIGINT)
                    elif action == "silence":
                        # Keep stdin open but cease heartbeat acknowledgements.
                        deadline = active_at + 6
                    else:
                        self.assertIn(action, ("observe", "capture", "io"))
            proc.wait(timeout=2)
            if active and action == "silence":
                self.assertGreater(time.monotonic() - active_at, 0.9, log)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=3)
            reader.join(timeout=2)
            proc.stdout.close()
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        self.assertLessEqual(log.count("MOCK executePlan"), 1, log)
        self.assertLessEqual(log.count("MOCK enable"), int(enable), log)
        self.assertFalse("FD STOP_CONFIRMED" in log and "FD STOP_UNCONFIRMED" in log, log)
        return log, proc.returncode

    def assert_normal_stop(self, log, enabled=False):
        expected = (["MOCK enable"] if enabled else []) + [
            "MOCK setMode", "MOCK executePlan", "FD ACTIVE", "MOCK stop",
            "FD STOP_CONFIRMED",
        ]
        self.assertEqual([x for x in log if x.startswith("MOCK ") or x in expected], expected, log)

    def test_stop(self):
        log, code = self.session()
        self.assert_normal_stop(log)
        self.assertEqual(code, 0, log)

    def test_explicit_outputs_only(self):
        for mode in ("--grip", "--io-only"):
            with self.subTest(mode=mode):
                log, code = self.session(action="io", io_mode=mode, before_start=True, commands=[
                    "DO8 {n} 0", "DO9 {n} 1", "AUX1 {n} 1", "AUX1 {n} 1", "AUX1 {n} 0",
                    "DO9 {n} 1", "DO8 {n} 1", "DO9 {n} 0", "DO8 {n} 0",
                    "DO1 {n} 1", "DO0 {n} 1", "DO9 0 1", "DO9 {n} 2",
                    "DO8 0 1", "DO8 {n} 2", "DO8 {n} 1\nSTOP",
                ])
                self.assertEqual(code, 0, log)
                self.assertEqual([x for x in log if x.startswith("MOCK write")], [
                    "MOCK writeDigitalOutput 1 1", "MOCK writeDigitalOutput 9 1",
                    "MOCK writeDigitalOutput 8 1", "MOCK writeDigitalOutput 9 0",
                    "MOCK writeDigitalOutput 8 0"], log)
                self.assertEqual([x.split()[3:] for x in log if x.startswith("FD IO_ACK ")],
                                 [["1", "1"], ["9", "1"], ["8", "1"], ["9", "0"], ["8", "0"]], log)
                self.assertEqual(sum(x.startswith("FD IO_REJECTED ") for x in log), 11, log)
                self.assertEqual(sum(x.endswith(" aux1_required") for x in log), 2, log)
                self.assertEqual(sum(x.endswith(" aux1_already_requested") for x in log), 1, log)
                if mode == "--io-only":
                    self.assertIn("FD IO_EXIT", log)
                    self.assertFalse(any(x.startswith("MOCK ") and "write" not in x for x in log), log)
                    self.assertNotIn("FD STOP_CONFIRMED", log)
                else:
                    self.assertIn("FD STOP_CONFIRMED", log)

    def test_io_only_never_controls_arm(self):
        for scene, enable in (("disabled", False), ("normal", True), ("busy", False)):
            with self.subTest(scene=scene, enable=enable):
                log, code = self.session(scene, io_mode="--io-only", enable=enable)
                self.assertFalse(any(x.startswith("MOCK ") for x in log), log)
                self.assertEqual("FD IO_EXIT" in log, scene == "disabled", log)
                self.assertEqual(code == 0, scene == "disabled", log)

    def test_io_failure_does_not_retry_or_abandon_active_plan(self):
        for scene in ("io-failure", "valve-failure"):
            with self.subTest(scene=scene):
                log, code = self.session(scene, "io", io_mode="--grip",
                                         commands=["AUX1 {n} 1", "DO9 {n} 1", "AUX1 {n} 1",
                                                   "DO8 {n} 1", "DO9 {n} 1", "PONG {n}"])
                self.assertEqual(code, 0, log)
                writes = ["MOCK writeDigitalOutput 1 1"]
                if scene == "valve-failure":
                    writes.append("MOCK writeDigitalOutput 9 1")
                self.assertEqual([x for x in log if x.startswith("MOCK write")], writes, log)
                self.assertEqual(sum(x.startswith("FD IO_ACK ") for x in log), len(writes)-1, log)
                ack = next(i for i, x in enumerate(log) if x.startswith("FD IO_UNCONFIRMED "))
                self.assertGreaterEqual(sum(x.startswith("FD PING ") for x in log[ack:]), 2, log)
                self.assertIn("FD STOP_CONFIRMED", log)

    def test_stop_preempts_powered_do9(self):
        log, code = self.session(action="io", io_mode="--grip",
                                 commands=["AUX1 {n} 1", "DO9 {n} 1\nSTOP"])
        self.assertEqual(code, 0, log)
        self.assertEqual([x for x in log if x.startswith("MOCK write")],
                         ["MOCK writeDigitalOutput 1 1"], log)
        self.assertIn("FD STOP_CONFIRMED", log)

    def test_wrong_plan_expiry_and_disallowed_modes(self):
        for mode, scene, reason in (("--grip", "slow-plan", "expired"),
                                    ("--grip", "switched-plan", "wrong_plan_state"),
                                    (None, "normal", "not_active_or_disallowed")):
            with self.subTest(scene=scene):
                log, code = self.session(scene, "io", io_mode=mode, commands=["AUX1 {n} 1"])
                self.assertEqual(code, 0, log)
                self.assertTrue(any(x.endswith(" " + reason) for x in log), log)
                self.assertFalse(any(x.startswith("MOCK write") for x in log), log)
                self.assertIn("FD STOP_CONFIRMED", log)

    def test_measured_flange_in_base_with_xyzw(self):
        log, code = self.session("disabled", "capture", enable=True, calibrate=True)
        self.assertEqual(code, 0, log)
        self.assert_normal_stop(log, enabled=True)
        rows = [x.split() for x in log if x.startswith("FD FLANGE ")]
        self.assertEqual([int(r[2]) for r in rows], [1, 2, 3])
        stamps = [int(r[3]) for r in rows]
        self.assertTrue(0 < stamps[0] < stamps[1] < stamps[2])
        for row in rows:
            self.assertEqual(len(row), 11)
            for actual, expected in zip(row[4:], [0.42, -0.13, 0.56, 0, 0.6, 0, 0.8]):
                self.assertAlmostEqual(float(actual), expected, places=12)

    def test_invalid_flange_excluded(self):
        for scene in ("identity", "bad-size", "bad-quaternion", "nan"):
            with self.subTest(scene=scene):
                log, code = self.session(scene, "capture", calibrate=True)
                self.assertEqual(code, 0, log)
                self.assert_normal_stop(log)
                self.assertEqual(log.count("FD INVALID_FLANGE"), 3, log)
                self.assertFalse(any(x.startswith("FD FLANGE ") for x in log), log)

    def test_flange_read_exception_stops(self):
        log, code = self.session("read-failure", "capture", calibrate=True)
        self.assertNotEqual(code, 0, log)
        self.assert_normal_stop(log)

    def test_eof_sigint_and_heartbeat_timeout(self):
        for action in ("eof", "sigint", "silence"):
            with self.subTest(action=action):
                log, _ = self.session(action=action)
                self.assert_normal_stop(log)

    def test_refuse_without_control_calls(self):
        for scene in ("busy", "missing", "disabled"):
            with self.subTest(scene=scene):
                log, code = self.session(scene)
                self.assertNotEqual(code, 0, log)
                self.assertNotIn("FD ACTIVE", log)
                self.assertFalse(any(line.startswith("MOCK ") for line in log), log)

    def test_explicit_enable(self):
        log, code = self.session("disabled", enable=True)
        self.assert_normal_stop(log, enabled=True)
        self.assertEqual(code, 0, log)

    def test_drop_and_stop_failure_are_unconfirmed(self):
        for scene in ("drop", "stop-fails"):
            with self.subTest(scene=scene):
                log, code = self.session(scene, "observe" if scene == "drop" else "stop")
                self.assertIn("MOCK executePlan", log)
                if scene == "stop-fails":
                    self.assertIn("MOCK stop", log)
                self.assertIn("FD STOP_UNCONFIRMED", log)
                self.assertNotEqual(code, 0, log)

    def test_end_and_fault_do_not_restart(self):
        for scene in ("ended", "fault"):
            with self.subTest(scene=scene):
                log, _ = self.session(scene, "observe")
                self.assertEqual(log.count("MOCK executePlan"), 1, log)
                self.assertIn("MOCK stop", log)
                self.assertTrue(
                    "FD STOP_CONFIRMED" in log or "FD STOP_UNCONFIRMED" in log, log
                )
                if scene == "ended":
                    self.assertIn("FD STOP_CONFIRMED", log)


if __name__ == "__main__":
    unittest.main(verbosity=2)
