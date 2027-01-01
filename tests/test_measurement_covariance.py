"""Static calibration binding and live research solver checks without cameras."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from holosync.measurement_covariance import CentroidCalibration
from holosync.research_fusion import ResearchFusion, research_platform_path


PLATFORM = research_platform_path()


class CalibrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "measurement.json"
        self.rig = dict(frontend={"mode":"rgbd_supported"}, measurement_covariance=str(self.path),
                        cameras=[dict(sensor_id=s, serial=str(i + 100), color_profile=[1280,720,30],
                            depth_profile=[640,480,30], T_workcell_camera={
                                "position":[0,0,i], "rotation":[0,0,0,1]}) for i,s in enumerate("AB")])
        self.cov = np.array([[1.,.15,0],[.15,2.,0],[0,0,3.]])*1.e-6
        self.cal = dict(schema_version=1, frame_id="workcell_z_up", mode="rgbd_supported",
                        cameras={c["sensor_id"]:dict(c,covariance_m2=(self.cov*k).tolist(),
                                                     sample_count=100)
                                 for c,k in zip(self.rig["cameras"],[1,9])})
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.cal),encoding="utf8")

    def test_camera_binding(self):
        for key, wrong in [("serial","998"),("color_profile",[1920,1080,30]),
                           ("depth_profile",[1280,720,30]),("T_workcell_camera",{})]:
            with self.subTest(key):
                row = self.cal["cameras"]["B"]
                old, row[key] = row[key], wrong
                self.write()
                with self.assertRaisesRegex(ValueError,key):
                    CentroidCalibration(self.rig,.12)
                row[key] = old
        self.write()
        self.rig["frontend"]["mode"] = "rgb_tabletop"
        with self.assertRaisesRegex(ValueError, "mode"):
            CentroidCalibration(self.rig,.12)
        self.cal["mode"] = "rgb_tabletop"
        del self.cal["cameras"]["B"]["depth_profile"]
        self.write()
        model = CentroidCalibration(self.rig,.12)
        self.assertEqual(len(model.manifest["sha256"]),64)
        self.assertEqual(model.manifest["cameras"]["A"]["sample_count"],100)

    def test_reject_unknown_frame_missing_or_invalid_noise(self):
        for bad in (np.zeros((3,3)),np.eye(2),np.triu(self.cov),np.eye(3)*-1.,np.full((3,3),np.nan)):
            self.cal["cameras"]["A"]["covariance_m2"] = bad.tolist()
            self.write()
            with self.assertRaisesRegex(ValueError,"covariance_m2"):
                CentroidCalibration(self.rig,.12)
        del self.cal["cameras"]["A"]
        self.write()
        with self.assertRaisesRegex(ValueError,"No measured"):
            CentroidCalibration(self.rig,.12)
        self.cal["frame_id"] = "ots_world"
        self.write()
        with self.assertRaisesRegex(ValueError,"workcell"):
            CentroidCalibration(self.rig,.12)

    def test_explicit_native_default_uses_original_solver_noise_only_for_one_relocated_view(self):
        row = self.cal["cameras"]["B"]
        row.update(noise_source="research_seg3d_default", sample_count=0, reason="No common stable targets")
        self.write()
        with self.assertRaisesRegex(ValueError, "invalid explicit"):
            CentroidCalibration(self.rig, .12)
        row.pop("covariance_m2")
        self.write()
        model = CentroidCalibration(self.rig, .12)
        self.assertEqual(model.detectors["B"], "seg3d")
        self.assertNotIn("covariance_m2", model.manifest["cameras"]["B"])
        self.assertNotIn("seg3d", model._models)
        self.assertIn(model.detectors["A"], model._models)
        self.rig["cameras"][1]["serial"] = "moved-again"
        with self.assertRaisesRegex(ValueError, "serial"):
            CentroidCalibration(self.rig, .12)

    @unittest.skipUnless((PLATFORM/"managers/fusion_manager.py").exists(), "optional checkout missing")
    async def test_real_native_quality_scaling_full_covariance_and_direct_override(self):
        for lookup in ("full","per_key"):
            try:
                solver = ResearchFusion(dict(self.rig,research_pose_lookup=lookup))
            except ModuleNotFoundError as exc:
                if exc.name=="gtsam":
                    self.skipTest("optional GTSAM package missing")
                raise
            views = {s: dict(position=[x,0.,.015],quality=.84,observed_at_s=2.,
                             received_at_s=2.01) for s,x in zip("AB",[.1,.102])}
            item = dict(name="item", views=views)
            r = (await solver.solve(1,[item]))["item"]
            self.assertEqual(r["sensors"],["A","B"])
            self.assertEqual(r["health"],"Reliable")
            self.assertNotIn("rotation_xyzw",r)
            self.assertAlmostEqual(r["position"][0],.1002,places=6)
            manager = solver._manager
            q = manager._get_system("item").quality
            obs = manager._step_observations[("item",1)][0]
            gamma = q.compute_gamma(obs)
            self.assertLess(gamma,1.)
            C = q.pose_covariance(obs)
            np.testing.assert_allclose(C[3:,3:],self.cov/gamma,atol=1e-14)
            np.testing.assert_allclose(C[:3,:3],np.eye(3)*solver._rot_var/gamma)
            for v in views.values():
                v.update(covariance=self.cov, observed_at_s=2.04, received_at_s=2.06)
            await solver.solve(2,[item])
            obs = manager._step_observations[("item",2)][0]
            np.testing.assert_allclose(q.pose_covariance(obs)[3:,3:],self.cov,atol=1.e-14)
            for v in views.values():
                v.pop("covariance")
                v.update(rotation_xyzw=[0,0,0,1], observed_at_s=3., received_at_s=3.01)
            pose = (await solver.solve(3,[dict(name="new",views=views)]))["new"]
            self.assertEqual(pose["health"],"Degraded")
            self.assertIn("rotation_xyzw",pose)
