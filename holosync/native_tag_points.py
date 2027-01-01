"""Measure a native RGB tag's center in the recorded RealSense depth optical frame."""
import json

import cv2
import numpy as np


class NativeTagPoints:
    def __init__(self, data, points, depth):
        import pyrealsense2 as rs
        intr = json.loads(data["sdk_color_intrinsics_json"].item())
        model = intr["model"].split(".")[-1]
        if model not in ("none", "brown_conrady", "inverse_brown_conrady", "kannala_brandt4", "ftheta"):
            raise ValueError(f"Unsupported native RGB deprojection model: {model}")
        self.intr = rs.intrinsics()
        self.intr.model = getattr(rs.distortion, model)
        for key in ("width", "height", "fx", "fy", "ppx", "ppy", "coeffs"):
            setattr(self.intr, key, intr[key])
        self.focal = np.array([self.intr.fx, self.intr.fy])
        if (not np.isfinite([*self.focal, self.intr.ppx, self.intr.ppy, *self.intr.coeffs]).all()
                or np.min(self.focal) <= 0):
            raise ValueError("Invalid native color intrinsics")
        self.rgb = data["native_color_rgb"]
        if (str(data["native_color_source_frame"].item()) != "realsense_color_optical"
                or self.rgb.dtype != np.uint8 or self.rgb.shape != (self.intr.height, self.intr.width, 3)):
            raise ValueError("Native RGB image does not match the recorded optical frame and profile")
        self.rotation = data["depth_to_color_rotation"]
        self.offset = data["depth_to_color_translation_m"]
        if (self.rotation.shape != (3, 3) or self.offset.shape != (3,) or not np.isfinite(self.offset).all()
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.rotation), 1., atol=1e-5)):
            raise ValueError("Invalid SDK depth-to-color extrinsic")
        valid = (np.isfinite(points).all(axis=2) & np.isfinite(depth) & (depth > .01)
                 & (np.abs(depth - points[:, :, 2]) <= .0001))
        color_points = points[valid] @ self.rotation.T + self.offset
        self.color_points = color_points[color_points[:, 2] > .01]
        self.ray_pixels = self.color_points[:, :2] / self.color_points[:, 2:] * self.focal
        self.deproject = rs.rs2_deproject_pixel_to_point

    def measure(self, quad):
        """Intersect the SDK color center ray with a small measured surface around it."""
        rays = np.asarray([self.deproject(self.intr, corner, 1.) for corner in quad.reshape(4, 2)])
        diagonal1, diagonal2 = np.cross(rays[0], rays[2]), np.cross(rays[1], rays[3])
        center = np.cross(diagonal1, diagonal2)
        if not np.isfinite(center).all() or abs(center[2]) < 1e-10:
            raise ValueError("Degenerate native color quadrilateral")
        ray = center / center[2]
        delta = self.ray_pixels - ray[:2] * self.focal
        # Stay well inside the decoded tag, including for a foreshortened square.
        polygon = np.float32((rays[:, :2] / rays[:, 2:] - ray[:2]) * self.focal)
        radius = min(6., .65 * cv2.pointPolygonTest(polygon, (0., 0.), True))
        near = np.einsum("ij,ij->i", delta, delta) < radius**2
        samples = self.color_points[near]
        if radius < 1.5 or len(samples) < 9:
            raise ValueError("Insufficient measured depth inside native tag center")
        hull = cv2.convexHull(np.float32(delta[near]))
        if cv2.pointPolygonTest(hull, (0., 0.), True) < 1.:
            raise ValueError("Native tag center is not surrounded by measured depth")
        centroid = samples.mean(axis=0)
        _, spread, vh = np.linalg.svd(samples-centroid, full_matrices=False)
        normal = vh[-1]
        residual = np.abs((samples-centroid) @ normal)
        rms = float(np.sqrt(np.mean(residual**2)))
        if (spread[1] < .001 or abs(normal @ ray) < .15 or np.ptp(samples[:, 2]) > .020
                or rms > .002 or residual.max() > .005):
            raise ValueError("Local measured depth crosses an edge or does not describe a single surface")
        color_xyz = ray * ((normal @ centroid) / (normal @ ray))
        depth_xyz = (color_xyz - self.offset) @ self.rotation
        if depth_xyz[2] <= .01 or not np.isfinite(depth_xyz).all():
            raise ValueError("Invalid color-ray intersection in depth coordinates")
        return {"optical_m": depth_xyz.tolist(), "normalized_ray_xy": (depth_xyz[:2]/depth_xyz[2]).tolist(),
                "native_corners_uv": quad.reshape(4, 2).tolist(), "local_depth_count": len(samples),
                "local_plane_rms_mm": rms*1000.}
