"""Run in a sourced ROS 2 Foxy workspace. Only start the offline fixture."""

import os
import re
import signal
import subprocess
import tempfile
import time
import unittest


def xyz(vector):
    return (vector.x, vector.y, vector.z)


class FixtureTopics(unittest.TestCase):
    def test_loopback(self):
        # Both participant processes inherit the same isolated domain before init.
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        os.environ["ROS_DOMAIN_ID"] = str(20 + os.getpid() % 70)
        import rclpy
        from geometry_msgs.msg import PoseStamped, WrenchStamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        node = rclpy.create_node("holosync_fixture_verifier")
        self.addCleanup(node.destroy_node)
        received = {}
        for name, message_type in (
            ("status", String), ("joint_states", JointState),
            ("tcp_pose", PoseStamped), ("external_wrench_tcp", WrenchStamped),
        ):
            received[name] = []
            node.create_subscription(
                message_type, "/holosync/rizon_fixture/" + name, received[name].append, 20
            )

        start_ns = time.time_ns()
        with tempfile.TemporaryFile(mode="w+") as log:
            process = subprocess.Popen(
                ["ros2", "run", "holosync_rizon_state", "read_state", "--fixture", "--samples", "40"],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 15
                while process.poll() is None and time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.05)
                if process.poll() is None:
                    self.fail("Fixture did not finish in 15 seconds")
                for _ in range(10):
                    rclpy.spin_once(node, timeout_sec=0.02)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            log.seek(0)
            output = log.read()
            self.assertEqual(process.returncode, 0, output[-2000:])
        end_ns = time.time_ns()
        published = [int(t) for t in re.findall(r"guest_read_time_ns=(\d+)", output)]
        self.assertEqual(len(published), 40, output[-1000:])
        self.assertEqual(published, sorted(set(published)))
        self.assertTrue(start_ns <= published[0] < published[-1] <= end_ns)

        counts = {name: len(messages) for name, messages in received.items()}
        print("ROS_DOMAIN_ID", os.environ["ROS_DOMAIN_ID"], "received", counts)
        self.assertTrue(all(count >= 2 for count in counts.values()), counts)
        # Status uses std_msgs/String. Only the three sensor messages have headers.
        for status in received["status"]:
            self.assertIn("source=fixture serial=OFFLINE_FIXTURE software=fixture dof=7", status.data)
        stamps = []
        for name in ("joint_states", "tcp_pose", "external_wrench_tcp"):
            times = [m.header.stamp.sec * 10**9 + m.header.stamp.nanosec for m in received[name]]
            self.assertEqual(times, sorted(set(times)), name)
            self.assertTrue(set(times).issubset(published), name)
            stamps.append(set(times))
        shared = set.intersection(*stamps)
        print("samples with identical read timestamps across three topics", len(shared))
        self.assertGreaterEqual(len(shared), 2)
        for joints in received["joint_states"]:
            self.assertEqual(list(joints.name), ["joint" + str(i) for i in range(1, 8)])
            self.assertEqual(list(joints.position), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
            self.assertEqual(list(joints.velocity), [0.0] * 7)
            self.assertEqual(list(joints.effort), [0.0] * 7)
        for tcp in received["tcp_pose"]:
            self.assertEqual(tcp.header.frame_id, "rizon_base")
            self.assertEqual(xyz(tcp.pose.position), (0.123, -0.456, 0.789))
            q = tcp.pose.orientation
            self.assertEqual((*xyz(q), q.w), (0.0, 0.6, 0.0, 0.8))
        for force in received["external_wrench_tcp"]:
            self.assertEqual(force.header.frame_id, "rizon_tcp")
            self.assertEqual(xyz(force.wrench.force), (1, 2, 3))
            self.assertEqual(xyz(force.wrench.torque), (0.1, 0.2, 0.3))


if __name__ == "__main__":
    unittest.main()
