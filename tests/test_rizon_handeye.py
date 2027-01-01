import json
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.rizon_handeye import solve
from holosync.spatial import RigidTransform


def rigid(p, degrees):
    return RigidTransform(p, Rotation.from_euler("xyz", degrees, degrees=True).as_quat())


BASE = rigid([1.3, -0.5, 1.7], [176, 28, 89])
MOUNT = rigid([.045, -.07, .215], [-158, 14, -53])


def make_samples(noisy=False, single_axis=False):
    rng = np.random.default_rng(203)
    def encode(pose):
        sign = rng.choice([-1., 1.])
        return dict(position=list(pose.position), rotation=(np.array(pose.rotation)*sign).tolist())

    rows = []
    for i in range(20):
        angles = rng.uniform(-43, 43, 3) + [177, 0, -50]
        if single_axis and i < 15:
            angles = [40, 0, 9*i]
        flange = rigid([.5, -.1, .36] + rng.uniform(-.2, .2, 3), angles)
        marker = BASE.compose(flange).compose(MOUNT)
        if noisy:
            marker = marker.compose(rigid(rng.normal(0, .00036, 3), rng.normal(0, .06, 3)))
        rows.append(dict(id=f"pose-{i}", split="fit" if i < 15 else "validation",
                         base_from_flange=encode(flange), ots_from_marker=encode(marker)))
    return rows


class HandEyeTests(unittest.TestCase):
    def test_recovery_and_inverse_with_quaternion_sign_changes(self):
        report = solve(make_samples())
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["quality_status"], "accepted")
        for key, truth in [("ots_from_robot", BASE), ("flange_from_marker", MOUNT),
                           ("robot_from_ots", BASE.inverse())]:
            pose = RigidTransform(**report[key])
            self.assertLess(math.dist(pose.position, truth.position), 1e-10)
            self.assertAlmostEqual(abs(np.dot(pose.rotation, truth.rotation)), 1, places=10)
        self.assertLess(report["validation"]["max_mm"], 1e-7)

    def test_noise_and_strict_holdout(self):
        data = make_samples(noisy=True)
        first = solve(data)
        self.assertEqual(first["quality_status"], "accepted")
        self.assertLess(math.dist(first["ots_from_robot"]["position"], BASE.position), .002)
        data[-1]["ots_from_marker"]["position"][0] += .029
        data[-1]["ots_from_marker"]["rotation"] = [0, 1, 0, 0]
        rejected = solve(data)
        self.assertEqual(rejected["quality_status"], "rejected")
        for key in ("fit", "ots_from_robot", "flange_from_marker", "geometry"):
            self.assertEqual(rejected[key], first[key])
        self.assertEqual(len(rejected["validation"]["per_pose"]), 5)
        self.assertGreater(rejected["validation"]["max_mm"], 25)
        self.assertTrue(any("validation.rotation_rms_deg" in r for r in rejected["reasons"]))

    def test_retain_fit_outlier(self):
        samples = make_samples(noisy=True)
        samples[1]["ots_from_marker"]["position"][1] -= .050
        report = solve(samples)
        self.assertEqual(report["quality_status"], "rejected")
        self.assertEqual(len(report["fit"]["per_pose"]), 15)
        self.assertGreater(report["fit"]["per_pose"][1]["error_mm"], 45)
        self.assertLess(report["validation"]["rms_mm"], 2.)

    def test_fit_only_must_supply_multiple_rotation_axes(self):
        data = make_samples(single_axis=True)
        with self.assertRaisesRegex(ValueError, "observable"):
            solve(data)
        data[0] = make_samples()[0]  # only one sample excites the second axis
        with self.assertRaisesRegex(ValueError, "observable"):
            solve(data)

    def test_reject_duplicates_and_bad_inputs(self):
        def duplicate(rows):
            rows[-1]["base_from_flange"] = rows[2]["base_from_flange"]
        for corrupt in (duplicate, lambda a: a.pop(), lambda a: a[0].update(split="validation"),
                        lambda a: a[-1].update(id=a[0]["id"]),
                        lambda a: a[2]["base_from_flange"].update(rotation=[0, 0, 0, 0]),
                        lambda a: a[1]["ots_from_marker"].update(position=[1, 2, float("nan")]),
                        lambda a: a[5]["base_from_flange"].update(position=[500, 30, 50])):
            with self.subTest(corrupt=corrupt):
                rows = make_samples()
                corrupt(rows)
                with self.assertRaises(ValueError):
                    solve(rows)


if __name__ == "__main__":
    unittest.main()
