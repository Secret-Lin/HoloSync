"""Bind calibrated centroid noise to the camera, mounting and frontend that produced it."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


class CentroidCalibration:
    """Workcell XYZ position noise in m². No identity, location or bias priors."""

    def __init__(self, config, rotation_variance):
        path = Path(config["measurement_covariance"]).resolve()
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        mode = config.get("frontend", {}).get("mode", "rgbd_original")
        if (not isinstance(data, dict) or data.get("schema_version") != 1
                or data.get("frame_id") != "workcell_z_up" or data.get("mode") != mode
                or config.get("frame_id", "workcell_z_up") != data["frame_id"]
                or not isinstance(data.get("cameras"), dict)):
            raise ValueError("Measurement covariance schema, workcell frame or frontend mode mismatch")
        self.manifest = dict(source=str(path), sha256=sha256(raw).hexdigest(),
                             mode=mode, frame_id=data["frame_id"], cameras={},
                             route="QualityScorer calibrated covariance / gamma, centroid only",
                             rotation_variance_rad2=rotation_variance)
        self.detectors = {}
        self._models = {}
        fields = ["serial", "color_profile", "T_workcell_camera"]
        if mode != "rgb_tabletop":
            fields.append("depth_profile")
        for camera in config["cameras"]:
            sensor = camera["sensor_id"]
            row = data["cameras"].get(sensor)
            if not isinstance(row, dict):
                raise ValueError(f"No measured position covariance for {sensor}")
            for key in fields:
                if key not in camera or row.get(key) != camera[key]:
                    raise ValueError(f"{sensor}: covariance profile mismatch for {key}")
            if row.get("noise_source") == "research_seg3d_default":
                if ("covariance_m2" in row or row.get("sample_count") != 0
                        or not isinstance(row.get("reason"), str) or not row["reason"].strip()):
                    raise ValueError(f"{sensor}: invalid explicit native-default covariance row")
                self.detectors[sensor] = "seg3d"
                self.manifest["cameras"][sensor] = dict(serial=camera["serial"], sample_count=0,
                    noise_source="research_seg3d_default", detector="seg3d", reason=row["reason"])
                continue
            n = row.get("sample_count")
            if type(n) is not int or n < 2:
                raise ValueError(f"{sensor}: covariance sample_count must be at least two")
            cov = np.asarray(row.get("covariance_m2"))
            if (cov.shape != (3, 3) or cov.dtype.kind not in "fiu" or not np.isfinite(cov).all()
                    or not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-15)
                    or np.linalg.eigvalsh(cov)[0] <= 0.):
                raise ValueError(f"{sensor}: expected a symmetric positive definite 3x3 covariance_m2")
            key = f"seg3d_centroid/{camera['serial']}"
            # A centroid is encoded with a neutral internal orientation. Its world
            # position noise therefore also occupies the Pose3 body XYZ block.
            model = np.eye(6) * rotation_variance
            model[3:, 3:] = cov
            self.detectors[sensor] = key
            self._models[key] = model
            self.manifest["cameras"][sensor] = dict(serial=camera["serial"], sample_count=n,
                covariance_m2=cov.tolist(), detector=key)

    def install(self, quality):
        """Install once on each owned graph, using the native calibration-file semantics.

        DetectionResult.covariance is already the final noise in the original
        manager, so passing the baseline there would skip quality adaptation.
        Per-detector keys keep this model away from 6D detections on the same camera.
        """
        for key, model in self._models.items():
            quality._calibrated_covariances[key] = model
            # Native integrity uses this scalar calibration index. The full
            # matrix above takes precedence in the factor and consensus path.
            quality._calibrated_sigmas[key] = (float(np.sqrt(model[0, 0])),
                                               float(np.sqrt(np.trace(model[3:, 3:]) / 3)))
