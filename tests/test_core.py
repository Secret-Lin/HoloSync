import math
import unittest

from holosync.scene import Scene, SceneError
from holosync.spatial import RigidTransform


class SpatialTests(unittest.TestCase):
    def test_known_axes_and_roundtrip(self):
        t = RigidTransform((2, 0, 0), (0, math.sqrt(0.5), 0, math.sqrt(0.5)))
        for actual, expected in zip(t.point((1, 0, 0)), (2, 0, -1)):
            self.assertAlmostEqual(actual, expected)
        original = (0.3, -2, 8)
        for actual, expected in zip(t.inverse().point(t.point(original)), original):
            self.assertAlmostEqual(actual, expected)

    def test_registration_chain(self):
        ow = RigidTransform((2, 3, 4), (0, 0, math.sqrt(.5), math.sqrt(.5)))
        wd = RigidTransform((1, 2, 0))
        dm = RigidTransform((.1, .2, .3))
        om = ow.compose(wd).compose(dm)
        estimated = om.compose(dm.inverse()).compose(wd.inverse())
        for actual, expected in zip(estimated.point((3, 2, 1)), ow.point((3, 2, 1))):
            self.assertAlmostEqual(actual, expected)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.obj = self.scene.apply("a", {"type": "create", "pose": {
            "position": [1, 2, 3], "rotation": [0, 0, 0, 1]}})

    def action(self, device, kind, revision):
        return self.scene.apply(device, {"type": kind, "object_id": self.obj["object_id"],
                                         "expected_revision": revision})

    def test_conflict_disconnect_and_stale_revision(self):
        self.action("a", "acquire", 1)
        with self.assertRaises(SceneError):
            self.action("b", "acquire", 2)
        self.assertTrue(self.scene.disconnect("a"))
        with self.assertRaises(SceneError):
            self.action("b", "acquire", 2)
        self.action("b", "acquire", 3)
        self.action("b", "delete", 4)
        self.assertEqual(self.scene.snapshot()["objects"], [])

    def test_invalid_update_does_not_mutate(self):
        self.action("a", "acquire", 1)
        before = self.scene.snapshot()
        with self.assertRaises(SceneError):
            self.scene.apply("a", {"type": "update", "object_id": self.obj["object_id"],
                                   "expected_revision": 2, "pose": {"position": [float("nan"), 0, 0],
                                                                      "rotation": [0, 0, 0, 1]}})
        self.assertEqual(before, self.scene.snapshot())


if __name__ == "__main__":
    unittest.main()
