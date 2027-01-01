"""Synthetic pinhole checks independent of the lab's frozen scene."""
from itertools import product
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from holosync.cube_rgb_tabletop import camera_geometry, detect_tabletop


class TabletopRgbTests(unittest.TestCase):
    def setUp(self):
        self.side = .04
        self.options = dict(table_z_m=.12, bounds_xy_m=[-.18, -.15, .18, .15])
        self.origin = np.array([.08, -.44, .87])
        self.rotation = Rotation.from_euler("x", -150., degrees=True).as_matrix()
        # A nontrivial depth-to-RGB baseline catches reversed extrinsic transforms.
        R_cd = Rotation.from_euler("y", 4., degrees=True).as_matrix()
        t_cd = [.058, .003, -.002]
        T = dict(position=(self.origin + self.rotation @ t_cd).tolist(),
                 rotation=Rotation.from_matrix(self.rotation @ R_cd).as_quat().tolist())
        self.camera = dict(T_workcell_camera=T)
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.K = np.array([[690., 0., 313.], [0., 710., 238.], [0., 0., 1.]])
        intr = dict(fx=690., fy=710., ppx=313., ppy=238., width=640, height=480, coeffs=[0.]*5)
        self.frame = SimpleNamespace(native_color_rgb=self.image,
            metadata=dict(sdk_color_intrinsics=intr, depth_to_color_rotation=R_cd.tolist(),
                          depth_to_color_translation_m=t_cd))

    def paint(self, xy, color, yaw=0., scale=1., hole=False):
        xyz = np.array([*xy, self.options["table_z_m"] + self.side / 2])
        corners = np.array(list(product((-1., 1.), repeat=3))) * self.side * scale / 2
        points = Rotation.from_euler("z", yaw, degrees=True).apply(corners) + xyz
        projected = (points - self.origin) @ self.rotation @ self.K.T
        pixel = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
        cv2.fillConvexPoly(self.image, cv2.convexHull(pixel), color)
        if hole:
            middle = tuple(np.rint(pixel.mean(axis=0)).astype(int))
            cv2.circle(self.image, middle, 6, (150, 150, 150), -1)
        return xyz

    def detect(self):
        return detect_tabletop(self.frame, self.camera, self.side, self.options)

    def test_native_rgb_only_rgb_extrinsics_and_yaw(self):
        _, _, origin, rotation = camera_geometry(self.frame, self.camera)
        np.testing.assert_allclose(origin, self.origin, atol=1e-10)
        np.testing.assert_allclose(rotation, self.rotation, atol=1e-10)
        expected = [self.paint((-.10, -.04), (220, 20, 10), 21., hole=True),
                    self.paint((.01, .07), (220, 20, 10), 42.),
                    self.paint((.11, -.08), (0, 190, 0), 58.)]
        found = sorted(self.detect(), key=lambda det: det["position"][0])
        self.assertEqual([d["color"] for d in found], ["red", "red", "green"])
        for target, detection in zip(expected, found):
            self.assertEqual(set(detection), {"color", "position", "quality"})
            self.assertLess(np.linalg.norm(detection["position"] - target), .002)
            self.assertAlmostEqual(detection["position"][2], .14)
            self.assertGreater(detection["quality"], .55)
            self.assertLessEqual(detection["quality"], 1.)

    def test_reject_outside_workspace_and_oversized_patch(self):
        self.paint((-.234, .05), (0, 0, 210))
        self.paint((.06, -.04), (0, 180, 0), scale=1.8)
        self.assertEqual(self.detect(), [])

    def test_reject_touching_same_color_pair_instead_of_false_midpoint(self):
        self.paint((-.02, 0.), (0, 0, 200))
        self.paint((.02, 0.), (0, 0, 200))
        self.assertEqual(self.detect(), [])

    def test_reject_missing_native_image_or_invalid_geometry(self):
        self.frame.native_color_rgb = None
        with self.assertRaises(ValueError):
            self.detect()
        self.frame.native_color_rgb = self.image
        self.options["table_z_m"] = 1.
        with self.assertRaises(ValueError):
            self.detect()
        self.options["table_z_m"] = .12
        self.frame.metadata["sdk_color_intrinsics"]["coeffs"][0] = .05
        with self.assertRaises(ValueError):
            self.detect()


if __name__ == "__main__":
    unittest.main()
