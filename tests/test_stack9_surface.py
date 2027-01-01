"""Offline work-surface geometry tests. No device or station files required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import math
import numpy as np

from holosync.rizon_grasp_height import GraspHeight
from holosync.rizon_stack9_motion import build_transfer, preview_survey_transfer
from holosync.spatial import RigidTransform
from holosync.stack9_surface import (PanelSurvey, edge_distance_mm, fit_plane, last_perimeter,
                                     observation_geometry, qr_axes)


class SurveyTests(TestCase):
    def setUp(self):
        self.frame = RigidTransform()
        points = [[-300,-200,-6],[-40,-200,-6],[40,-200,-4],[300,-200,-4],
                  [300,200,-4],[40,200,-4],[-40,200,-6],[-300,200,-6]]
        self.panels = PanelSurvey.fit(self.frame,points,0)
        self.height = GraspHeight(25.273,25.,"witness",5.)
        self.recorded = RigidTransform((.1,.05,.142),(1,0,0,0))
        self.home,self.metrics = observation_geometry(self.frame,self.frame,self.recorded,self.height,
                                                       .0295,30.,0.,1000.)
        self.layout = dict(layout_kind="survey_preview",motion_authorized=False,
            cube_side_m=.0295,layers_bottom_to_top=["red","green","blue"],table_normal_xyz=[0,0,1],
            sites=[dict(id="S1",surface_center_xyz=[-.15,0.,-.006])],
            observation_tolerance_m=dict(planar=.010,height=.009))
        self.move = dict(color="red",object_id="red-1",layer=1,site="S1",
                         source_center_ots_m=[.15,0,.01075],place_center_ots_m=[-.15,0,.00875])

    def test_last_session_only_no_stale_fallback(self):
        header = "info, Sample #, X (in mm), Y (in mm), Z (in mm), RMSE (in mm)\n"
        one = "measurement, 1, 1, 2, 3, 0.1\n"
        two = "measurement, 2, 2, 3, 4, 0.2\n"
        with TemporaryDirectory() as folder:
            path = Path(folder)/"probe.csv"
            path.write_text(header+one+header+one+two)
            self.assertAlmostEqual(last_perimeter(path,2)[1,1],3.)
            path.write_text(header+one+two+header+one)
            with self.assertRaises(ValueError):
                last_perimeter(path,2)
            path.write_text(header+two+one)
            with self.assertRaises(ValueError):
                last_perimeter(path,2)

    def test_concave_outline_does_not_fill_notch(self):
        xy = np.array([[0,0],[10,0],[10,10],[5,5],[0,10]],float)
        self.assertLess(edge_distance_mm(xy,[5,7]),0)
        self.assertGreater(edge_distance_mm(xy[::-1],[2,3]),0)
        self.assertEqual(edge_distance_mm(xy,[10,2]),0)

    def test_bad_perimeter_and_degenerate_plane(self):
        points = self.panels.points.copy()
        points[[0,4]] = points[[4,0]]
        with self.assertRaisesRegex(ValueError,"Crossing"):
            PanelSurvey.fit(self.frame,points,0)
        with self.assertRaises(ValueError):
            fit_plane([[0,0,0],[0,1,0],[0,2,0],[1,2,0]])

    def test_independent_panels_and_held_out_errors(self):
        self.assertAlmostEqual(self.panels.project([100,0,500])["workcell_mm"][2],-4.)
        self.assertAlmostEqual(self.panels.project([-100,0,500])["workcell_mm"][2],-6.)
        self.assertLess(self.panels.planes["left"]["loo_max_mm"],1.e-8)
        self.assertEqual(self.panels.upper_datum_mm(),0.)
        k = fit_plane([[0,0,0],[0,1,0],[1,1,0],[1,0,1]])
        self.assertAlmostEqual(k["loo_max_mm"],1.)

    def test_ots_y_up_reprojection(self):
        b = RigidTransform((.2,.1,.3),(-math.sqrt(.5),0,0,math.sqrt(.5)))
        xyz = np.array([b.point(p*.001) for p in self.panels.points])*1000
        survey = PanelSurvey.fit(b,xyz,0)
        r = survey.project([100,200,300])
        np.testing.assert_allclose(r["surface_center_xyz"],[.1,.094,.3],atol=1.e-9)
        self.assertAlmostEqual(r["height_above_mm"],106.)

    def test_qr_only_sets_planar_direction(self):
        pts = [[0,1,15],[1,1,12],[1,0,11],[0,0,9],[.5,.5,11]]
        _,axes = qr_axes(pts,[0,0,1])
        np.testing.assert_allclose(axes,[[1,0,0],[0,-1,0]])
        with self.assertRaises(ValueError):
            qr_axes([pts[3],pts[2],pts[1],pts[0],pts[4]],[0,0,1])

    def test_home_uses_worst_horizontal_entry_not_local_extrapolation(self):
        frame = RigidTransform((0,0,.001),(0,math.sin(.004),0,math.cos(.004)))
        pose,info = observation_geometry(frame,self.frame,self.recorded,self.height,.0295,30.,0.,1000.)
        self.assertEqual(pose.position,(.1,.05,.160))
        self.assertEqual(pose.rotation,self.recorded.rotation)
        self.assertAlmostEqual(info["min_wc_height_mm"],149.25)
        self.assertGreater(info["min_horizontal_entry_base_z_mm"],158.)

    def test_pick_uses_own_panel_and_carry_stays_high(self):
        job = preview_survey_transfer(self.move,self.layout,self.frame,self.home,self.height,self.panels)
        pts = {x.name:x.position_base_m for x in job.actions}
        self.assertAlmostEqual(pts["down_to_source"][2],.03075-.004)
        self.assertAlmostEqual(pts["lower_to_support"][2],.03075-.006)
        for k in ("above_source","carry","withdraw","return_overhead"):
            self.assertAlmostEqual(pts[k][2],self.home.position[2])
        with self.assertRaisesRegex(ValueError,"before live use"):
            build_transfer(self.move,self.layout,self.frame,self.home,self.height)

    def test_wrong_height_and_old_home_rejected(self):
        with self.assertRaisesRegex(ValueError,"below"):
            preview_survey_transfer(self.move,self.layout,self.frame,self.recorded,self.height,self.panels)
        self.layout["sites"][0]["surface_center_xyz"][2] = -.001
        with self.assertRaisesRegex(ValueError,"Site differs"):
            preview_survey_transfer(self.move,self.layout,self.frame,self.home,self.height,self.panels)
