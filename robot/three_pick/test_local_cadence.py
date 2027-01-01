"""Linux offline-only Stack9 replay. Run in the directory of test_guest.py
and pick_fixture, e.g. python3 -I -B - < test_local_cadence.py.

The fixture replaces the RDK device. The trajectory and reply delays come from
pick_20261215_185212_074796/resume_02. No live session, SSH or camera is used.
"""
import itertools
import math
from pathlib import Path
import sys
import time
import unittest


# move_01_S2_red/planned.json. The fixture starts from its own lower park
# position. The horizontal leg uses both recorded endpoints without rescaling.
ABOVE_HOME = (.6984051861958523, -.04069468507627347, .14548415909660953)
ABOVE_SOURCE = (.6688911002602769, -.24508234076570798, .14444053245877642)
PARK = (.6985918879508972, -.04050702229142189, .10345160961151123)
# One repeated excerpt of motion-wrench.jsonl, seq 1040..1079. Differences
# between before_exchange and after_exchange, rounded to 0.1 ms. Sleep on the
# simulated host only. We do not scale the guest clock or change its deadlines.
REPLY_MS = (
    .6, .9, 20.8, 1.9, .6, 20.8, 5.1, .8, .8, 19.6,
    .8, 2.4, .7, 6.1, 13.2, .9, .6, 19.7, .7, .8,
    .6, 17.2, .7, 5.1, .5, 12.9, 8.1, .8, .6, 20.9,
    .7, .8, 1.1, 17.8, .6, 4.6, .6, 18.3, 1.3, .8,
)


def xyz(point):
    return " ".join(f"{v:.12f}" for v in point)


HAS_FIXTURE = sys.platform.startswith("linux") and Path("pick_fixture").is_file()


@unittest.skipUnless(HAS_FIXTURE, "Requires the Linux offline fixture directory")
class LocalCadence(unittest.TestCase):
    def setUp(self):
        self.assertFalse(Path("pick_fixture").is_symlink())
        self.assertFalse(Path("test_guest.py").is_symlink())
        import test_guest
        self.driver = test_guest.PickGuest()
        prefix, _ = self.driver.stack_actions()
        self.actions = prefix + ["STACK_UP " + xyz(ABOVE_HOME),
                                 "STACK_ACROSS " + xyz(ABOVE_SOURCE)]

    def run_fixture(self, moving):
        rc, states, log = self.driver.run_guest(self.actions, "park", moving=moving,
                                                stack_batch=True)
        self.assertIn("PK FEATURE CAMERA_STACK_BATCH_V9", log)
        self.assertTrue(log.endswith("PK STOP_CONFIRMED"), log[-1400:])
        self.assertNotRegex(log, r"PK DONE \d+ (STACK_DOWN|CLOSE)")
        return rc, states, log

    def test_delayed_host_does_not_clock_the_trajectory(self):
        delays = itertools.cycle(REPLY_MS)
        replies = 0

        def reply():
            nonlocal replies
            replies += 1
            time.sleep(next(delays) / 1000)
            return "PONG"

        rc, states, log = self.run_fixture(reply)
        self.assertEqual(rc, 0, log[-1400:])
        self.assertGreaterEqual(replies, len(REPLY_MS))
        self.assertRegex(log, r"PK DONE \d+ STACK_ACROSS")
        rates = self.driver.rates(log)
        self.assertEqual([r["op"] for r in rates], ["STACK_UP", "STACK_ACROSS"])
        length = 1000 * math.dist(ABOVE_HOME, ABOVE_SOURCE)
        expected = length / 80 + 2  # 80 mm/s cruise and two 2-second ramps
        across = rates[-1]
        print(f"Offline S2 red {length:.3f} mm | {replies} delayed MOVING replies | "
              f"{across}", flush=True)
        self.assertAlmostEqual(float(across["planned_s"]), expected, places=5)
        self.assertEqual(float(across["peak_mm_s"]), 80.)
        # Use the actual local send counters. Consecutive host states need
        # not describe consecutive controller targets.
        sends = int(across["sends"])
        seconds = float(across["seconds"])
        self.assertGreaterEqual(sends, math.ceil(expected / .005))
        self.assertAlmostEqual(float(across["hz"]), (sends-1)/seconds, delta=.01)
        self.assertGreaterEqual(float(across["hz"]), 180.)
        self.assertLessEqual(float(across["hz"]), 201.)
        self.assertGreaterEqual(seconds, expected - .01)
        self.assertLess(seconds, expected + 1.5)
        self.assertGreater(float(across["max_step_mm"]), .18)
        for rate in rates:
            self.assertLessEqual(float(rate["max_step_mm"]), .400001)
        # Flange orientation and tool offset are constant in this fixture.
        for start, end, low, high in zip(states[0], states[-1], PARK, ABOVE_SOURCE):
            self.assertAlmostEqual(end-start, high-low, places=8)
        self.driver.wrench_rows(log)

    def test_delayed_ack_pauses_without_catching_up(self):
        # A single 85 ms reply should pause an already moving trajectory
        # without reaching the 150 ms hard stop. Use a 5 mm fixture lift.
        self.actions[-2:] = ["STACK_UP " + xyz((*PARK[:2], PARK[2]+.005))]
        replies = 0

        def reply():
            nonlocal replies
            replies += 1
            if replies == 10:
                time.sleep(.085)
            return "PONG"

        rc, states, log = self.run_fixture(reply)
        self.assertEqual(rc, 0, log[-1400:])
        self.assertRegex(log, r"PK DONE \d+ STACK_UP")
        rate, = self.driver.rates(log)
        print(f"Offline 85 ms reply | {rate}", flush=True)
        self.assertGreaterEqual(float(rate["paused_ms"]), 40.)
        self.assertGreaterEqual(float(rate["max_gap_ms"]), 40.)
        self.assertLessEqual(float(rate["max_step_mm"]), .050001)
        self.assertAlmostEqual(states[-1][2] - states[0][2], .005, places=8)

    def test_host_interruption_during_lift(self):
        for response, error in (("STOP", None), ("timeout", "movement_heartbeat"),
                                ("EOF", "host_closed"), ("invalid", "invalid_sequence")):
            with self.subTest(response=response):
                replies = iter(("PONG", "PONG", "PONG", response))

                def reply():
                    result = next(replies)
                    if result == "STOP":
                        time.sleep(.085)  # Stop must also be serviced while paused.
                    return result

                rc, _, log = self.run_fixture(reply)
                self.assertIn(" MOVING ", log)
                self.assertNotRegex(log, r"PK DONE \d+ STACK_")
                self.assertEqual(rc, 2 if error else 0, log[-1400:])
                if error:
                    self.assertIn(f"PK ERROR {error}", log)
                else:
                    self.assertNotIn("PK ERROR ", log)

    def test_no_first_point_without_timely_pong_or_on_queued_action(self):
        for response, error in (("timeout","movement_heartbeat"),
                                ("OPEN","invalid_sequence"),
                                ("PONG \nSTOP",None)):
            with self.subTest(response=response):
                rc, _, log = self.run_fixture(response)
                self.assertIn("PK FIXTURE_SENDS 0\n", log)
                self.assertEqual(rc, 2 if error else 0, log[-1400:])
                if error:
                    self.assertIn("PK ERROR "+error, log)
                self.assertNotRegex(log, r"PK DONE \d+ STACK_")

    def test_force_trip_while_waiting_for_silent_host(self):
        replies = iter(("PONG", "PONG", "PONG", "timeout"))
        rc, _, log = self.driver.run_guest(self.actions, "stack-wrench-while-paused",
                                           moving=lambda: next(replies), stack_batch=True)
        self.assertEqual(rc, 2, log[-1400:])
        event = self.driver.wrench_trip(log)
        self.assertEqual(event["motion_op"], "STACK_UP")
        self.assertNotIn("PK ERROR movement_heartbeat", log)
        self.assertNotRegex(log, r"PK DONE \d+ STACK_")


if __name__ == "__main__":
    if not HAS_FIXTURE:
        sys.exit("Run in the Linux pick_fixture directory. No live binary is used.")
    sys.path.insert(0,str(Path.cwd()))
    unittest.main(verbosity=2)
