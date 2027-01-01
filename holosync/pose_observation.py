"""Anonymous measurements crossing the sensor / shared-world boundary.

Position-only uncertainties use the declared frame in m². Pose uncertainties
use GTSAM right/body tangent order (rotation rad, translation m), including
cross terms. Only the association stage supplies an object name.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
from scipy.spatial.transform import Rotation

from .spatial import RigidTransform, multiply, quaternion


def _name(value, label):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"Invalid {label}")
    return value


def _scalar(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Expected finite {label}")
    return float(value)


def _array(value, shape, label):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite {label} with shape {shape}")
    return arr.astype(float, copy=False)


def _covariance(value, size):
    arr = _array(value, (size, size), "covariance")
    if not np.allclose(arr, arr.T, rtol=1e-8, atol=1e-15):
        raise ValueError("Covariance must be symmetric")
    arr = .5 * (arr + arr.T)
    eigenvalues, axes = np.linalg.eigh(arr)
    if eigenvalues[0] < -max(1e-18, 1e-12 * eigenvalues[-1]):
        raise ValueError("Covariance must be positive semidefinite")
    if eigenvalues[0] < 0:
        # Round-off in a rank-deficient plane estimate is not negative variance.
        arr = (axes * np.maximum(eigenvalues, 0.)) @ axes.T
    return tuple(map(tuple, arr.tolist()))


@dataclass(frozen=True, slots=True)
class PoseObservation:
    """One capture, in a right-handed frame. No inferred rotation or identity."""

    sensor_id: str
    frame_id: str
    observed_at_s: float
    position_m: tuple
    quality: float
    rotation_xyzw: tuple | None = None
    covariance: tuple | None = None

    def __post_init__(self):
        _name(self.sensor_id, "sensor ID")
        _name(self.frame_id, "frame ID")
        object.__setattr__(self, "observed_at_s", _scalar(self.observed_at_s, "capture time"))
        quality = _scalar(self.quality, "quality")
        if not 0 <= quality <= 1:
            raise ValueError("Quality must be in [0, 1]")
        object.__setattr__(self, "quality", quality)
        xyz = _array(self.position_m, (3,), "position")
        object.__setattr__(self, "position_m", tuple(xyz.tolist()))
        if self.rotation_xyzw is not None:
            q = _array(self.rotation_xyzw, (4,), "xyzw quaternion")
            object.__setattr__(self, "rotation_xyzw", quaternion(q))
        if self.covariance is not None:
            size = 3 if self.rotation_xyzw is None else 6
            object.__setattr__(self, "covariance", _covariance(self.covariance, size))

    def as_dict(self):
        return dict(sensor_id=self.sensor_id, frame_id=self.frame_id, observed_at_s=self.observed_at_s,
                    position_m=list(self.position_m), quality=self.quality,
                    rotation_xyzw=list(self.rotation_xyzw) if self.rotation_xyzw else None,
                    covariance=[list(row) for row in self.covariance] if self.covariance else None,
                    covariance_basis="body_rot_rad_trans_m" if self.rotation_xyzw else "frame_xyz_m")

    def in_frame(self, target_frame_id, target_from_source: RigidTransform):
        """Apply a deterministic registration. Mount uncertainty is not included.

        The covariance of a body perturbation is invariant under deterministic
        left multiplication. Position errors in the source axes rotate with it.
        """
        cov = self.covariance
        rotation = None
        if self.rotation_xyzw is not None:
            rotation = multiply(target_from_source.rotation, self.rotation_xyzw)
        elif cov is not None:
            r = Rotation.from_quat(target_from_source.rotation).as_matrix()
            cov = r @ np.asarray(cov) @ r.T
        return PoseObservation(self.sensor_id, target_frame_id, self.observed_at_s,
                               target_from_source.point(self.position_m), self.quality, rotation, cov)

    def to_detection(self, *, object_name, sync_group, world_frame="ots_world", detector="seg3d",
                     received_at_s=None, factory=None):
        """After association, adapt a measured world pose for the original FusionManager.

        Set received_at_s on live paths in the capture clock domain. Offline
        replay may omit it when receive timestamps were not recorded.
        """
        if self.rotation_xyzw is None:
            raise ValueError("Position-only input cannot supply a measured 6D pose")
        if self.frame_id != world_frame:
            raise ValueError("Transform into the declared solver world frame before fusion")
        _name(object_name, "associated object name")
        if detector not in ("seg3d", "foundationpose", "dope", "m3t", "megapose"):
            raise ValueError("Unsupported original detector route")
        if isinstance(sync_group, bool) or not isinstance(sync_group, Integral) or sync_group < 0:
            raise ValueError("Expected a nonnegative integer sync group")
        host = self.observed_at_s if received_at_s is None else _scalar(received_at_s, "receive time")
        if factory is None:
            from core.types import DetectionResult
            factory = DetectionResult
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(self.rotation_xyzw).as_matrix()
        matrix[:3, 3] = self.position_m
        return factory(t_host=host, capture_time=self.observed_at_s, sync_group=int(sync_group),
                       source=f"{self.sensor_id}/{detector}/{object_name}", detector=detector,
                       object_name=object_name, sensor_type="world", pose_world=matrix,
                       score=self.quality, covariance=None if self.covariance is None else np.array(self.covariance))


def sample_position_stats(positions_m, reference_m=None):
    """Static repeated measurements of one point from one sensor, all in the same frame.

    The unbiased sample covariance describes scatter around the mean. Bias is
    reported separately, only when an independent reference is supplied.
    """
    x = np.asarray(positions_m)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("At least two repeated 3D positions are required")
    x = _array(x, (len(x), 3), "positions")
    mean = x.mean(axis=0)
    diff = x - mean
    cov = diff.T @ diff / (len(x) - 1)
    bias = None if reference_m is None else (mean - _array(reference_m, (3,), "reference")).tolist()
    return dict(count=len(x), mean_m=mean.tolist(), covariance_m2=cov.tolist(), bias_m=bias,
                jitter_rms_m=float(np.sqrt(np.sum(diff**2) / len(x))))
