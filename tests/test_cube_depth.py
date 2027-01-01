import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.cube_depth import estimate_cube_center


def visible_faces(rotation, center, axes=(0, 1, 2), fraction=1.):
    points = []
    values = np.linspace(-.02, -.02 + .04 * fraction, 15)
    for axis in axes:
        face = np.zeros((len(values) ** 2, 3))
        face[:, axis] = .02
        face[:, (axis + 1) % 3] = np.repeat(values, len(values))
        face[:, (axis + 2) % 3] = np.tile(values, len(values))
        points.append(face @ rotation.T + center)
    return np.concatenate(points)


class CubeDepthTests(unittest.TestCase):
    def test_rotated_three_face_center_is_reconstructed_from_surfaces(self):
        rotation = Rotation.from_euler('xyz', [7, -12, 31], degrees=True).as_matrix()
        center = np.array([.7, .3, .62])
        cloud = visible_faces(rotation, center)
        result = estimate_cube_center(cloud, center + rotation @ np.ones(3))
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.center, center, atol=.0003)
        self.assertEqual(result.face_count, 3)

    def test_full_single_face_recovers_hidden_half_width(self):
        rotation = Rotation.from_euler('xyz', [15, -20, 30], degrees=True).as_matrix()
        center = np.array([.4, -.1, .52])
        result = estimate_cube_center(visible_faces(rotation, center, axes=(2,)),
                                      center + rotation[:, 2])
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.center, center, atol=.0003)

    def test_partial_single_face_is_rejected_instead_of_shifting_center(self):
        cloud = visible_faces(np.eye(3), np.zeros(3), axes=(2,), fraction=.5)
        self.assertIsNone(estimate_cube_center(cloud, [0, 0, 1]))

    def test_two_faces_need_span_along_remaining_dimension(self):
        cloud = visible_faces(np.eye(3), np.zeros(3), axes=(0, 1))
        result = estimate_cube_center(cloud, [1, 1, 1])
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.center, 0, atol=.0003)
        partial = cloud[cloud[:, 2] < 0]
        self.assertIsNone(estimate_cube_center(partial, [1, 1, 1]))


if __name__ == '__main__':
    unittest.main()
