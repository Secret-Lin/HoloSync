"""Integration tests with the original checkout and iSAM2, no devices or network."""
import json
from pathlib import Path
import unittest

import numpy as np

from holosync.research_fusion import ResearchFusion, research_platform_path


RIG = {"cameras": [{"sensor_id": f"cam{i}", "serial": str(1234 + i)} for i in range(3)]}
PLATFORM = research_platform_path()


def item(*xs, name="red-1", **measurement):
    views = {f"cam{i}": dict(position=[x, .2, .015], quality=.9, observed_at_s=74.3 + i*.003,
                              received_at_s=74.325 + i*.003, **measurement)
             for i, x in enumerate(xs)}
    return dict(name=name, color="red", views=views)


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_checkout_fails_closed(self):
        with self.assertRaisesRegex(FileNotFoundError, "FusionManager"):
            ResearchFusion(dict(RIG, research_platform_path=Path(__file__)))


@unittest.skipUnless((PLATFORM / "managers/fusion_manager.py").is_file(), "optional research checkout absent")
class NativeFusionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        try:
            self.solver = ResearchFusion(RIG)
        except ModuleNotFoundError as exc:
            if exc.name == "gtsam":
                self.skipTest("optional GTSAM package absent")
            raise

    async def test_per_key_equivalent_to_full_graph_readout(self):
        full = ResearchFusion(dict(RIG, research_pose_lookup="full"))
        for group in range(22):
            x = .10 + group * .002
            obs = [item(x, x + .001, x + (.40 if group % 3 == 0 else .002))]
            for view in obs[0]["views"].values():
                for key in ("observed_at_s", "received_at_s"):
                    view[key] += group / 30.
            a = (await self.solver.solve(group, obs))["red-1"]
            b = (await full.solve(group, obs))["red-1"]
            for key in ("position", "covariance"):
                np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=1e-10)
            for key in ("health", "sensors"):
                self.assertEqual(a[key], b[key])

    async def test_live_consensus_selects_only_supporting_views(self):
        self.assertFalse(self.solver.manifest["offline_replay"])
        self.assertTrue(self.solver.manifest["enable_revisable_consensus"])
        self.assertTrue(self.solver.manifest["use_adaptive_covariance"])
        result = await self.solver.solve(17, [item(.1, .102, .9), item(.5, .5, name="red-2")])
        json.dumps(result, allow_nan=False)
        self.assertEqual(set(result), {"red-1", "red-2"})
        first = result["red-1"]
        self.assertEqual(first["sensors"], ["cam0", "cam1"])
        self.assertAlmostEqual(first["position"][0], .101, places=4)
        self.assertNotIn("rotation_xyzw", first)
        self.assertEqual(first["health"], "Degraded")
        self.assertEqual(np.shape(first["covariance"]), (3, 3))
        self.assertEqual(await self.solver.solve(18, [item()]), {})

    async def test_measured_orientation_and_body_covariance(self):
        obj = item(.1, .1, rotation_xyzw=[0, 0, 1, 1], detector="foundationpose",
                   covariance=np.diag([.01, .01, .01, 1e-6, 4e-6, 2e-6]))
        result = (await self.solver.solve(30, [obj]))["red-1"]
        self.assertEqual(result["health"], "Reliable")
        np.testing.assert_allclose(np.abs(result["rotation_xyzw"]), [0, 0, .5**.5, .5**.5], atol=1e-8)
        np.testing.assert_allclose(result["covariance"], np.diag([2e-6, .5e-6, 1e-6]), atol=1e-12)

    async def test_clocks_and_centroid_covariance_survive_transport(self):
        obj = item(.1, covariance=np.eye(3)*1e-6)
        msg = self.solver._message(5, obj["name"], "cam0", obj["views"]["cam0"])
        self.assertEqual((msg.capture_time, msg.t_host), (74.3, 74.325))
        self.assertEqual(msg.source, "realsense/1234/seg3d/red-1")
        np.testing.assert_allclose(msg.covariance[3:, 3:], np.eye(3)*1e-6)
        with self.assertRaises(ValueError):
            await self.solver.solve(7, [item(np.nan)])
        self.assertEqual(await self.solver.solve(8, [item(.1, .5, .9)]), {})
