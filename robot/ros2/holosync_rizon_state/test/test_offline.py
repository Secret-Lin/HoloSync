"""Run with Python in a sourced Foxy workspace. No valid robot IP pair is used."""

import subprocess
import unittest


def run_node(*arguments):
    return subprocess.run(
        ["ros2", "run", "holosync_rizon_state", "read_state", *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=15,
        check=False,
    )


class OfflineTests(unittest.TestCase):
    def test_fixture(self):
        result = run_node("--fixture", "--once")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("source=fixture serial=OFFLINE_FIXTURE"), 1)
        self.assertIn("tcp_rizon_base_xyz_m_xyzw=[0.123, -0.456, 0.789, 0, 0.6, 0, 0.8]", result.stdout)
        self.assertIn("estimated_external_wrench_rizon_tcp_N_Nm=[1, 2, 3, 0.1, 0.2, 0.3]", result.stdout)
        self.assertIn("q_rad=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]", result.stdout)

    def test_sample_limit(self):
        result = run_node("--fixture", "--samples", "3")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("guest_read_time_ns="), 3)

    def test_inspect_fixture_is_offline(self):
        result = run_node("--fixture", "--inspect", "--samples", "10")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("tcp_identity=false"), 10)
        self.assertNotIn("PLAN-FreeDriveAuto_available=", result.stdout)
        self.assertNotIn("source=rdk", result.stdout)

    def test_rejected_before_initialization(self):
        for args in ((), ("--connect",), ("--connect", "--fixture"),
                     ("--fixture", "--samples", "0"), ("--fixture", "--samples", "601"),
                     ("--fixture", "--once", "--samples", "2"),
                     ("--fixture", "--robot-ip", "192.0.2.1"),
                     ("--connect", "--local-ip", "192.0.2.2"),
                     ("--connect", "--robot-ip", "192.0.2.1"),
                     ("--connect", "--local-ip", "bad-ip")):
            with self.subTest(args=args):
                result = run_node(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("read_state (--fixture | --connect", result.stdout)
                self.assertNotIn("source=", result.stdout)


if __name__ == "__main__":
    unittest.main()
