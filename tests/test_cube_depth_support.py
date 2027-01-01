import unittest
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import numpy as np

from holosync.color_sort import ColorSortBoard
from holosync.color_sort_hardware import frontend_options
from holosync.cube_depth_support import attach_depth, supplement
from holosync.cube_multiview import extract_regions, region_bearing, triangulate_views
from holosync.research_workflow import corroborated_depth, fuse_triangulated_cohort, select_rig_measurements


class DepthSupplementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.side = .03
        self.plane = [0,0,1,0]
        self.spec = dict(T_workcell_camera=dict(position=[0,0,.5], rotation=[1,0,0,0]))
        intr = dict(width=96,height=96,fx=600.,fy=600.,ppx=48.,ppy=48.,coeffs=[0]*5)
        meta = dict(sdk_color_intrinsics=intr, depth_to_color_rotation=np.eye(3).tolist(),
                    depth_to_color_translation_m=[0.]*3, parallel_depth_status="ready",
                    depth_capture_monotonic_s=10.004, color_capture_monotonic_s=10.,
                    color_frame_number=8, depth_frame_number=19)
        rgb = np.zeros((96,96,3), np.uint8)
        rgb[29:68,29:68,1] = 255
        self.frame = SimpleNamespace(sensor_id="A", observed_at_s=10., received_at_s=10.090,
                                     metadata=meta, sequence=8, native_color_rgb=rgb)
        self.masks = []
        self.regions = extract_regions(self.frame,self.spec,self.side,component_masks=self.masks)
        self.z = np.full((96,96),np.nan,np.float32)
        self.z[30:67:3,30:67:3] = .470
        self.frames = [self.frame, SimpleNamespace(sensor_id="B", observed_at_s=10.008,
                       received_at_s=10.100, metadata={})]
        self.features = {"A":self.regions,"B":[]}

    def run_depth(self, joint=(), claimed=()):
        attach_depth(self.frame,self.spec,self.side,self.regions,self.masks,self.z)
        return supplement(joint,self.features,claimed,self.frames,self.side,self.plane,
                          skew=.035,earliest=9.8)

    def test_one_camera_has_measured_range_and_preserves_rgb(self):
        self.assertEqual(triangulate_views(self.features,self.side), [])
        self.assertEqual(self.regions, extract_regions(self.frame,self.spec,self.side))
        item, = self.run_depth()
        np.testing.assert_allclose(item["position"], [0,0,.015],atol=.001)
        self.assertEqual(item["sensors"],["A"])
        self.assertEqual(item["samples"],169)
        self.assertTrue(np.all(np.linalg.eigvalsh(item["covariance_m2"]) > 0))
        self.assertEqual(triangulate_views(self.features,self.side), [])
        self.z[30:67:3,30:67:3] = .440
        elevated, = self.run_depth()
        self.assertAlmostEqual(elevated["position"][2], .045, places=3)

    def test_no_measured_points_no_range(self):
        self.z[:] = 0.
        self.z[30:33,30:33] = .470
        self.assertFalse(self.run_depth())
        self.assertNotIn("depth", self.regions[0])

    def test_single_view_does_not_double_count_or_reuse_joined_components(self):
        self.assertFalse(self.run_depth(claimed={id(self.regions[0])}))
        # Same ray in an unused third camera with a wrong range.
        self.assertFalse(self.run_depth(joint=[dict(color='green',position=[0.,0.,.09])]))
        self.assertFalse(self.run_depth(joint=[dict(color='blue',position=[0.,0.,.016])]))
        self.regions[0]["fragments"]=[0,1]
        self.assertFalse(self.run_depth())

    def test_no_stale_future_or_wrong_frame_fallback(self):
        for change in (dict(parallel_depth_status="late"),dict(depth_capture_monotonic_s=10.04),
                       dict(depth_capture_monotonic_s=9.97),dict(color_frame_number=7)):
            with self.subTest(change=change):
                old = self.frame.metadata
                self.frame.metadata = dict(old,**change)
                self.assertFalse(self.run_depth())
                self.frame.metadata = old

    def test_mode_is_explicit(self):
        self.assertEqual(frontend_options(dict(frontend=dict(mode="rgb_multiview"))),dict(mode="rgb_multiview"))
        with self.assertRaisesRegex(ValueError,"parallel_depth"):
            frontend_options(dict(frontend=dict(mode="rgbd_supported",parallel_depth=True)))

    def test_only_an_unambiguous_recent_location_can_be_supplemented(self):
        board = ColorSortBoard(clock=lambda:10.12,frame_id="workcell_z_up",expected_camera_ids=["A","B"],targets={})
        candidate, = self.run_depth()
        def allowed():
            return corroborated_depth(board,[],[candidate],10.,self.side)
        self.assertEqual(allowed(), [])
        known = dict(color="green",position=[.001,0.,.015],last_seen=9.96)
        board.tracks["known"] = known
        self.assertEqual(allowed(), [candidate])
        self.assertFalse(corroborated_depth(board,[known],[candidate],10.,self.side))
        board.tracks["other"] = dict(known,position=[-.005,0.,.015])
        self.assertEqual(allowed(), [])
        board.tracks.pop("other")
        known["last_seen"] = 0.
        self.assertEqual(allowed(), [])

    async def test_depth_uses_actual_sensor_and_a_single_factor(self):
        board = ColorSortBoard(clock=lambda:10.12,frame_id="workcell_z_up",expected_camera_ids=["A","B"],targets={})
        depth, = self.run_depth()
        async def solve(seq, objects):
            obj, = objects
            self.assertEqual(set(obj["views"]),{"A"})
            return {obj["name"]:dict(sensors=["A"], health="ok",position=depth["position"],
                                     covariance=depth["covariance_m2"])}
        solver = Mock(solve=AsyncMock(side_effect=solve))
        with self.assertRaisesRegex(ValueError,"current RGB-D"):
            await fuse_triangulated_cohort(board,solver,self.frames,[],10.,0,None,.5,
                depth_supplements=[dict(depth,depth_frame_number=18)])
        solver.solve.assert_not_awaited()
        board._apply_clusters(9.95, [dict(color="green", position=[0.,0.,.015],quality=.9,
            sensors=["A","B"],times=[9.95],camera_observations={})], {}, 9.95)
        await fuse_triangulated_cohort(board,solver,self.frames,[],10.,0,None,.5,
                                        depth_supplements=[depth])
        row, = board.snapshot()["tracks"]
        self.assertEqual(row["sensors"],["A"])
        self.assertNotIn("triangulation",row)
        self.assertEqual(row["camera_observations"]["A"]["depth_capture_at_s"],10.004)


class TouchingDepthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # One connected green silhouette, two physical ranges. No stack,
        # target coordinates, inventory count or prior track is supplied.
        image = np.zeros((128,128,3), np.uint8)
        image[36:66,36:66,1] = image[62:86,67:91,1] = 255
        image[61:66,63:72,1] = 255
        self.z = np.full(image.shape[:2], np.nan, np.float32)
        self.z[38:64:2,38:64:2] = .485
        self.z[64:84:2,69:89:2] = .615
        intr = dict(width=128,height=128,fx=500.,fy=500.,ppx=64.,ppy=64.,coeffs=[0]*5)
        meta = dict(sdk_color_intrinsics=intr, depth_to_color_rotation=np.eye(3).tolist(),
                    depth_to_color_translation_m=[0.]*3, parallel_depth_status="ready",
                    depth_capture_monotonic_s=9.996, color_capture_monotonic_s=10.,
                    color_frame_number=8, depth_frame_number=19)
        self.a = SimpleNamespace(sensor_id="A",observed_at_s=10.,metadata=meta,sequence=8,native_color_rgb=image)
        self.b = SimpleNamespace(sensor_id="B",observed_at_s=10.002,metadata={},sequence=9)
        self.spec = dict(T_workcell_camera=dict(position=[0,0,.7],rotation=[1,0,0,0]))
        self.masks = []
        self.regions = extract_regions(self.a,self.spec,.03,component_masks=self.masks)
        self.assertEqual(len(self.regions),1)
        self.measure()
        self.board = SimpleNamespace(tracks={},association_radius_m=.12,fusion_radius_m=.014,quality_threshold=.55)
        self.solver = Mock()
        self.solver.score_centroid.side_effect = lambda r: dict(r, quality_decision=dict(trace_m2=.001))

    def measure(self):
        attach_depth(self.a,self.spec,.03,self.regions,self.masks,self.z)

    def other_view(self, offset=0.):
        # A second calibrated camera observes just the nearer cube. Change
        # the distance along A's bearing to simulate an accidental intersection.
        a = self.regions[0]["depth_parts"][0]
        point = np.array(a["depth"]["position"]) + offset*np.array(a["ray"])
        origin = np.array([.29,0.,.65])
        forward = point-origin
        forward /= np.linalg.norm(forward)
        right = np.cross(forward,[0,0,1])
        right /= np.linalg.norm(right)
        rot = np.column_stack((right,np.cross(forward,right),forward))
        K = np.diag([500.,500.,1.])
        return region_bearing("green",[-13,-18,27,37],900,K,origin,rot)

    def choose(self, other=(), *, owners=None, earliest=9.8):
        return select_rig_measurements(self.board,self.solver,[self.a,self.b],
                    {"A":self.regions, "B":list(other)},[],owners or {},10.,.03,None,
                    skew=.035,earliest=earliest)

    def test_separate_only_after_two_supported_ranges_and_a_fresh_stereo_match(self):
        near, far = self.regions[0]["depth_parts"]
        self.assertGreater(np.linalg.norm(np.subtract(near["depth"]["position"],far["depth"]["position"])),.1)
        self.assertEqual(self.choose(), ([],[]))
        self.assertEqual(self.a.observed_at_s,10.)
        joint, depth = self.choose([self.other_view()])
        item, = joint
        self.assertEqual(depth,[])
        self.assertEqual(item["sensors"],["A","B"])
        self.assertEqual(item["depth_split_times_s"],{"A":9.996})
        self.assertEqual(self.a.observed_at_s,9.996)
        self.assertEqual(len(self.regions),1)
        np.testing.assert_allclose(item["position"],near["depth"]["position"],atol=.005)

    def test_neither_used_pixels_nor_wrong_ranges_generate_a_new_cube(self):
        b = self.other_view()
        for region in (self.regions[0],b):
            self.assertEqual(self.choose([b],owners={id(region):None}),([],[]))
        self.assertEqual(self.choose([self.other_view(.10)]),([],[]))
        self.assertEqual(self.a.observed_at_s,10.)

    def test_expired_depth_must_not_split_or_change_exposure_time(self):
        b = self.other_view()
        self.assertEqual(self.choose([b],earliest=9.996),([],[]))
        self.a.metadata["depth_capture_monotonic_s"]=9.96
        self.assertEqual(self.choose([b]),([],[]))
        self.assertEqual(self.a.observed_at_s,10.)

    def test_other_camera_disagrees_in_range_despite_matching_bearing(self):
        b = self.other_view()
        point = self.regions[0]["depth_parts"][0]["depth"]["position"]
        b["depth"] = dict(position=(np.asarray(point)+.1*np.asarray(b["ray"])).tolist(),
                          quality=.8,samples=40,covariance_m2=(np.eye(3)*1.e-5).tolist())
        self.b.metadata = dict(self.a.metadata,color_frame_number=9,depth_capture_monotonic_s=10.001)
        self.assertEqual(self.choose([b]),([],[]))
        self.assertEqual(self.a.observed_at_s,10.)
        self.b.metadata["parallel_depth_status"]="late"
        self.assertEqual(len(self.choose([b])[0]),1)

    async def test_split_timestamp_rechecked_before_graph_submission(self):
        joint,_ = self.choose([self.other_view()])
        self.a.received_at_s = self.b.received_at_s = 10.1
        self.a.metadata["depth_frame_number"] = None
        board = ColorSortBoard(clock=lambda:10.12,frame_id="workcell_z_up",expected_camera_ids=["A","B"],targets={})
        with self.assertRaisesRegex(ValueError,"matching current depth"):
            await fuse_triangulated_cohort(board,self.solver,[self.a,self.b],joint,9.996,0,None,.5)
        self.solver.solve.assert_not_called()

    def test_missing_second_surface_or_one_plane_does_not_split(self):
        for value in (np.nan,.485):
            self.z[64:84:2,69:89:2] = value
            self.measure()
            self.assertNotIn("depth_parts",self.regions[0])
