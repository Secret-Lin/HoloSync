from collections import Counter
from itertools import product
import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from holosync.cube_multiview import extract_regions, table_plane_from_layout, triangulate_views


SIDE = .0295
HSV = {"red": (1, 185, 180), "green": (64, 78, 150), "blue": (96, 185, 170)}


def render(camera_position, cubes, *, occluded_columns=None):
    origin = np.array(camera_position)
    forward = np.array([.68, .21, .14])-origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right, np.cross(forward,right), forward])
    image = np.full((280, 400, 3), 70, np.uint8)
    corners = np.array(list(product((-.5, .5), repeat=3))) * SIDE
    for color, center in sorted(cubes, key=lambda c: -np.linalg.norm(c[1]-origin)):
        vertices = (center+corners-origin) @ rotation
        uv = vertices[:,:2]/vertices[:,2,None] * 400. + [200.,140.]
        rgb = cv2.cvtColor(np.uint8([[HSV[color]]]), cv2.COLOR_HSV2RGB)[0,0]
        cv2.fillConvexPoly(image,cv2.convexHull(np.rint(uv).astype(np.int32)),rgb.tolist())
    if occluded_columns is not None:
        image[:, slice(*occluded_columns)] = 70
    intr = dict(width=400, height=280, fx=400., fy=400., ppx=200., ppy=140., coeffs=[0]*5)
    meta = dict(sdk_color_intrinsics=intr, depth_to_color_rotation=np.eye(3).tolist(),
                depth_to_color_translation_m=[0.]*3)
    cam = dict(T_workcell_camera=dict(position=origin.tolist(), rotation=Rotation.from_matrix(rotation).as_quat().tolist()))
    frame = SimpleNamespace(native_color_rgb=image, metadata=meta)
    return extract_regions(frame,cam,SIDE)


class CubeMultiviewTests(unittest.TestCase):
    def test_surveyed_plane_preserves_signed_distance_in_workcell_coordinates(self):
        # Generate a tilted plane, then transform the three support sites into OTS.
        normal = np.array([0., .6, .8])
        surface = .12 * normal
        points = np.array([surface, surface+[.2, 0., 0.], surface+[0., .16, -.12]])
        rotation = Rotation.from_euler("xyz", [25., -43., 71.], degrees=True)
        origin = np.array([.3, .8, -.2])
        transform = dict(rotation=rotation.as_quat().tolist(), position=origin.tolist())
        layout = dict(table_normal_xyz=rotation.apply(normal).tolist(), sites=[
            dict(surface_center_xyz=point.tolist()) for point in rotation.apply(points)+origin])
        plane = np.array(table_plane_from_layout(layout, transform))
        np.testing.assert_allclose(plane, [*normal, .12], atol=1e-10)
        centers = points + normal * (.5 * SIDE)
        np.testing.assert_allclose(centers @ plane[:3] - plane[3], .5 * SIDE, atol=1e-10)
        layout["sites"][1]["surface_center_xyz"] = (rotation.apply(points[1]+.005*normal)+origin).tolist()
        with self.assertRaises(ValueError):
            table_plane_from_layout(layout, transform)

    def test_table_support_softly_corrects_only_partial_near_surface_measurements(self):
        center = np.array([.68, .21, .14])
        cube = [("blue", center)]
        partial = render([.70, .26, .60], cube, occluded_columns=(0,198))
        side = render([1.05, .21, .57], cube)
        data = {"above":partial, "side":side}
        unassisted, = triangulate_views(data, SIDE)
        surface = center[2] - SIDE/2
        plane = [0., 0., 1., surface]
        corrected, = triangulate_views(data, SIDE, table_plane=plane)
        self.assertTrue(corrected["table_support_used"])
        variance = np.array(unassisted["covariance_m2"])
        cross = variance[:, 2]
        expected = variance-np.outer(cross,cross)/(variance[2,2]+(.10*SIDE)**2)
        np.testing.assert_allclose(corrected["covariance_m2"], expected, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(expected) > 0.))
        self.assertLess(unassisted["position"][2], corrected["position"][2])
        self.assertLess(corrected["position"][2], center[2])  # Retain image evidence.
        self.assertLess(np.linalg.norm(corrected["position"]-center), .004)
        self.assertGreater(np.linalg.norm(unassisted["position"]-center), .008)
        self.assertEqual(triangulate_views({"above":partial}, SIDE, table_plane=plane), [])
        # The same image evidence represents a raised cube if the table is lower.
        for height in (SIDE, 2*SIDE, .2):
            with self.subTest(height=height):
                elevated = [0., 0., 1., surface-height]
                raw = triangulate_views(data, SIDE, table_plane=elevated)
                self.assertEqual(raw, [unassisted])
        # A bad match below the table must not be lifted onto its surface.
        self.assertEqual(triangulate_views(data, SIDE, table_plane=[0.,0.,1.,center[2]+SIDE]), [])

    def test_complete_silhouettes_do_not_flip_to_side_only_on_a_pixel_change(self):
        # Static capture with a visible top. Perturb the height of one
        # silhouette while holding all three centre bearings fixed.
        a = dict(color="green", origin=[.208441,.348915,1.255944], ray=[.117787,-.136322,-.983638],
                 pixel_axes=[[-1.001648,.005357,-.120686],[.009436,.993679,-.136584]],
                 focal_over_cos=1381.12, box=[758,402,40,42], area=1294)
        b = dict(color="green", origin=[.966712,.378019,.859803], ray=[-.576794,-.185213,-.795616],
                 pixel_axes=[[-.056263,.984477,-.188390],[.814313,-.065302,-.575147]],
                 focal_over_cos=1371.36, box=[833,555,51,53], area=2079)
        c = dict(color="green", origin=[-.556752,.400638,.536105], ray=[.847267,-.210089,-.487853],
                 pixel_axes=[[-.164038,-.994580,.143416],[-.507404,-.012672,-.875764]],
                 focal_over_cos=1408.23, box=[1184,325,58,60], area=2624)
        centers = []
        for height in (51, 52, 53):
            b["box"][3] = height
            owners = {}
            item, = triangulate_views({"a":[a],"b":[b],"c":[c]}, SIDE, owners=owners)
            self.assertEqual(item["sensors"], ["a","b","c"])
            self.assertEqual(owners, {id(a):0, id(b):0, id(c):0})
            centers.append(item["position"])
        self.assertLess(np.linalg.norm(np.ptp(centers,axis=0)), .001)

    def test_split_silhouette_requires_a_matching_camera_and_counts_once(self):
        center = np.array([.68, .21, .14])
        cube = [("green", center)]
        split = render([.18, .05, .43], cube, occluded_columns=(198,202))
        anchor, = render([.42, .67, .37], cube)
        self.assertEqual(len(split), 3)
        self.assertEqual([r["fragments"] for r in split if "fragments" in r], [[0, 1]])
        self.assertEqual(triangulate_views({"a":split}, SIDE), [])
        self.assertEqual(triangulate_views({"a":split, "b":[dict(anchor, color="blue")]}, SIDE), [])
        # Two plausible anchor candidates must not let the original halves
        # supply a second detection after their union has been selected.
        for anchors in ([anchor], [anchor, anchor]):
            owners = {}
            row, = triangulate_views({"a":split, "b":anchors}, SIDE, owners=owners)
            self.assertEqual(owners, {id(split[0]):None, id(split[1]):None, id(anchor):0})
            self.assertEqual(row["joined_fragment_sensors"], ["a"])
            self.assertEqual(row["sensors"], ["a", "b"])
            np.testing.assert_allclose(row["position"], center, atol=.002)

    def test_two_split_views_cannot_confirm_each_other_or_count_both_halves(self):
        center = np.array([.68, .21, .14])
        cube = [("green", center)]
        views = {name: render(position, cube, occluded_columns=(198, 202))
                 for name, position in (("a", [.18, .05, .43]), ("b", [.42, .67, .37]))}
        for regions in views.values():
            self.assertEqual([r["fragments"] for r in regions if "fragments" in r], [[0, 1]])
        # Without a full view, either half may spuriously match a different half.
        self.assertEqual(triangulate_views(views, SIDE), [])
        views["c"] = render([1.05, .21, .57], cube)
        recovered, = triangulate_views(views, SIDE)
        self.assertIn("c", recovered["sensors"])
        np.testing.assert_allclose(recovered["position"], center, atol=.002)

    def test_nearby_same_colour_cubes_remain_distinct_despite_union_candidate(self):
        centers = [np.array([x,.21,.14]) for x in (.662, .698)]
        cubes = [("green", p) for p in centers]
        views = {"a":render([.68,.67,.37], cubes), "b":render([.68,-.27,.45], cubes)}
        self.assertTrue(any("fragments" in row for rows in views.values() for row in rows))
        result = triangulate_views(views, SIDE)
        self.assertEqual(len(result), 2)
        self.assertFalse(any("joined_fragment_sensors" in row for row in result))
        np.testing.assert_allclose(sorted(r["position"] for r in result), centers, atol=.002)

    def test_full_view_multiple_same_colour_and_partial_views(self):
        # All cubes lie past the old calibration board edge. No target is on
        # the design layer heights and the lower block is blue.
        cubes = [("green",np.array([.65,.2,.14])), ("blue",np.array([.65,.2,.14-SIDE])),
                 ("green",np.array([.72,.26,.09]))]
        observations = {str(i):render(position,cubes) for i,position in enumerate(
                        ([.18,.05,.43], [.42,.67,.37], [1.05,.21,.57]))}
        # A green component that is visible in only one view has no depth.
        observations["0"].extend(render([.18,.05,.43], [("red", np.array([.6,.13,.18]))]))
        result = triangulate_views(json.loads(json.dumps(observations)), SIDE)
        self.assertEqual(Counter(r["color"] for r in result), {"green":2, "blue":1})
        for color,truth in cubes:
            row = min((r for r in result if r["color"]==color),key=lambda r:np.linalg.norm(r["position"]-truth))
            self.assertLess(np.linalg.norm(row["position"]-truth), .012)
            self.assertGreaterEqual(len(set(row["sensors"])), 2)
            self.assertTrue(np.linalg.eigvalsh(row["covariance_m2"]).min()>0)

    def test_unmatched_or_degenerate_bearings_do_not_create_objects(self):
        data = render([.18,.05,.43], [("green", np.array([.65,.2,.14]))])
        self.assertGreater(len(data),0)
        self.assertEqual(triangulate_views({"a":data},SIDE), [])
        self.assertEqual(triangulate_views({"a":data, "b":[]},SIDE), [])
        self.assertEqual(triangulate_views({"a":data, "b":data},SIDE), [])

    def test_sparse_component_needs_an_independent_strong_geometric_match(self):
        cube = [("green", np.array([.65, .2, .14]))]
        left, = render([.18, .05, .43], cube)
        right, = render([.42, .67, .37], cube)
        width, height = right["box"][2:]
        sparse = dict(right, area=round(.35*width*height), needs_geometry=True)
        found, = triangulate_views({"a": [left], "b": [sparse]}, SIDE)
        self.assertEqual(found["geometry_confirmed_sensors"], ["b"])
        np.testing.assert_allclose(found["position"], cube[0][1], rtol=0, atol=.006)
        self.assertEqual(triangulate_views({"b": [sparse]}, SIDE), [])
        self.assertEqual(triangulate_views({"a": [dict(left, needs_geometry=True)], "b": [sparse]}, SIDE), [])
        # Marginally clearing the ordinary fill gate in another view is not
        # independent positive evidence for a sparse fragment.
        anchor_w, anchor_h = left["box"][2:]
        marginal = dict(left, area=round(.43*anchor_w*anchor_h))
        self.assertEqual(triangulate_views({"a": [marginal], "b": [sparse]}, SIDE), [])
        # A same-color background patch in another direction doesn't confirm it.
        away = dict(sparse, ray=[-v for v in sparse["ray"]])
        self.assertEqual(triangulate_views({"a": [left], "b": [away]}, SIDE), [])
        tiny = dict(sparse, box=[*sparse["box"][:2], 5, 4], area=16)
        self.assertEqual(triangulate_views({"a": [left], "b": [tiny]}, SIDE), [])

    def test_weak_regions_do_not_replace_or_duplicate_confirmed_strong_pairs(self):
        cube = [("blue", np.array([.65, .2, .14]))]
        a, = render([.18, .05, .43], cube)
        b, = render([.42, .67, .37], cube)
        c, = render([1.05, .21, .57], cube)
        prior = triangulate_views({"a":[a], "b":[b]}, SIDE)
        # A third, sparse view cannot displace a confirmed two-camera pair.
        self.assertEqual(triangulate_views({"a":[a], "b":[b], "c":[dict(c, needs_geometry=True)]}, SIDE), prior)
        # Disjoint components compatible with the same center are not a new cube.
        split = {"a": [a, a], "b": [b, dict(b, needs_geometry=True)]}
        self.assertEqual(triangulate_views(split, SIDE), prior)

    def test_background_red_patch_cannot_steal_the_real_cube_bearing(self):
        # Native RGB regions from the same exposure group. Camera 2 sees both
        # the cube and a smaller red patch near the arm. The patch happens to
        # intersect camera 1's cube bearing more closely than the cube does.
        cube_cam1 = dict(color="red", origin=[.18205, .18342, 1.00639],
                         ray=[.162734, .065686, -.984481], focal_over_cos=613.562,
                         pixel_axes=[[.99670, .05948, .16872], [.06684, -.99510, -.05535]],
                         box=[508, 227, 26, 20], area=354)
        origin2 = [.87214, 1.43984, .73688]
        patch_cam2 = dict(color="red", origin=origin2, ray=[-.390319, -.845496, -.364400],
                          focal_over_cos=626.098,
                          pixel_axes=[[-.91602, .41063, .02842], [.14804, .34350, -.95559]],
                          box=[484, 100, 10, 8], area=58)
        cube_cam2 = dict(color="red", origin=origin2, ray=[-.355965, -.798283, -.485832],
                         focal_over_cos=611.609,
                         pixel_axes=[[-.92019, .39843, .01954], [.18487, .45134, -.87707]],
                         box=[472, 180, 15, 16], area=227)
        # Translating the reference origin also checks an elevated cube with
        # identical image evidence. The association needs no tabletop prior.
        for dz, cam2 in ((0., [patch_cam2, cube_cam2]), (.25, [cube_cam2, patch_cam2])):
            with self.subTest(dz=dz):
                views = {"1": [cube_cam1], "2": cam2}
                offset = np.array([0., 0., dz])
                shifted = {key: [dict(r, origin=np.asarray(r["origin"]) + offset) for r in regions]
                           for key, regions in views.items()}
                result, = triangulate_views(shifted, SIDE)
                np.testing.assert_allclose(result["position"], np.array([.34417, .25061, .01396]) + offset,
                                           rtol=0, atol=.002)

    def test_crossing_rays_require_consistent_physical_silhouettes(self):
        center = np.array([.65, .2, .14])
        observations = {}
        for i, camera in enumerate(([.18, .05, .43], [.42, .67, .37])):
            region, = render(camera, [("green", center)])
            observations[str(i)] = [region]
        self.assertEqual(len(triangulate_views(observations, SIDE)), 1)
        # One camera still sees a well-resolved silhouette while part of the
        # side is occluded in the other. The valid pair must survive.
        partial = json.loads(json.dumps(observations))
        region = partial["1"][0]
        expected = region["focal_over_cos"] * SIDE / np.linalg.norm(center - region["origin"])
        width, height = round(.65 * expected), round(.55 * expected)
        x, y, old_w, old_h = region["box"]
        region["box"] = [x+(old_w-width)//2, y+(old_h-height)//2, width, height]
        region["area"] = round(.75 * width * height)
        self.assertEqual(len(triangulate_views(partial, SIDE)), 1)
        # Small pieces of coloured background fall on the very same bearings.
        # Each has a valid pixel count and aspect ratio, but the contours do
        # not have the projected size of a cube at the ray intersection.
        for (region,) in observations.values():
            expected = region["focal_over_cos"] * SIDE / np.linalg.norm(center - region["origin"])
            width, height = round(.68 * expected), round(.48 * expected)
            x, y, old_w, old_h = region["box"]
            region["box"] = [x+(old_w-width)//2, y+(old_h-height)//2, width, height]
            region["area"] = round(.85 * width * height)
        self.assertEqual(triangulate_views(observations, SIDE), [])


if __name__=="__main__":
    unittest.main()
