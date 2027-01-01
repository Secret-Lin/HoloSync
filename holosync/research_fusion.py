"""Live adapter to the original revisable-consensus FusionManager.

The rig has already registered sensor positions in the common workcell.
This module owns neither object association nor task state. One solve call
contains all views for the current group, with times in the same host clock.
"""
import asyncio
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .pose_observation import PoseObservation
from .measurement_covariance import CentroidCalibration


_dll_dir = None
# Native graph sensor for a *joint* intersection. Its component cameras do
# not supply independent 3D centroids. The source remains stable as views vary.
RGB_RIG_SOURCE = "rgb_multiview"


def research_platform_path(override=None):
    """Use an explicit checkout or the pinned data_fusion Git submodule."""
    path = override or os.getenv("HOLOSYNC_RESEARCH_PLATFORM_PATH")
    if path:
        return Path(path).expanduser().resolve()
    return (Path(__file__).resolve().parents[1] / "external" / "data_fusion").resolve()


def _import_gtsam():
    global _dll_dir
    try:
        import gtsam
    except ModuleNotFoundError as exc:
        if exc.name != "gtsam" or os.name != "nt":
            raise
        # On Windows a project venv can inherit the matching native library
        # from its own Conda base interpreter. No changes to that environment.
        base = Path(sys.base_prefix)
        if _dll_dir is None and (base / "Library/bin").is_dir():
            _dll_dir = os.add_dll_directory(str(base / "Library/bin"))
        sys.path.append(str(base / "Lib/site-packages"))
        import gtsam
    return gtsam


def _load(root):
    """Load one checkout per process, restoring the caller's Python search path."""
    if not (root / "managers/fusion_manager.py").is_file():
        raise FileNotFoundError(
            f"Missing FusionManager in {root}. Run 'git submodule update --init "
            "external/data_fusion' or set HOLOSYNC_RESEARCH_PLATFORM_PATH. See docs/fusion.md."
        )
    if not (root / "core/pose_consensus.py").is_file():
        raise RuntimeError(f"Incompatible checkout at {root}. Use the pinned data_fusion "
                           "revision with core/pose_consensus.py. See docs/fusion.md.")
    old_path, old_flag = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        try:
            gtsam = _import_gtsam()
        except ModuleNotFoundError as exc:
            if exc.name != "gtsam":
                raise
            raise ModuleNotFoundError(
                "Research fusion requires the GTSAM Python bindings. See docs/fusion.md.",
                name="gtsam",
            ) from exc
        sys.path.insert(0, str(root))
        from config import BackendConfig, FusionConfig
        from core.event_bus import EventBus
        from core.types import DetectionResult
        from managers import fusion_manager
        for module in ("config", "core.event_bus", "core.types", "core.pose_consensus",
                       "common.structured_log", "managers.fusion_manager"):
            path = Path(sys.modules[module].__file__).resolve()
            if not path.is_relative_to(root):
                raise ImportError(f"Unexpected source for {module}: {path}. Restart with one checkout.")
        if not fusion_manager._GTSAM_AVAILABLE:
            raise ImportError("FusionManager requires GTSAM. See docs/fusion.md.")
        if (not {"capture_time", "sensor_type"} <= DetectionResult.__dataclass_fields__.keys()
                or not hasattr(FusionConfig, "enable_revisable_consensus")
                or not hasattr(FusionConfig, "enable_world_revision_checkpoint")):
            raise RuntimeError(f"Incompatible data_fusion API in {root}. See docs/fusion.md.")
        return BackendConfig, EventBus, DetectionResult, fusion_manager.FusionManager, gtsam.__file__
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag


class _PoseValues:
    """Read the requested keys on the current iSAM2 instance, without copying the graph.

    The world-pose path uses only exists/atPose3, between solver updates.
    Construct a new view per query because a revision can replace the solver.
    """
    def __init__(self, isam):
        self.exists = isam.valueExists
        self.atPose3 = isam.calculateEstimatePose3


class ResearchFusion:
    """Use in one event loop, with a single ordered producer of complete groups."""

    def __init__(self, config):
        root = research_platform_path(config.get("research_platform_path"))
        Config, Bus, self._detection, Manager, gtsam_path = _load(root)
        cfg = Config()
        cfg.calibration.tag_cube.result_path = ""  # inputs already in common coordinates
        self._sources = {c["sensor_id"]: f"realsense/{c['serial']}" for c in config["cameras"]}
        self._reverse = {v: k for k, v in self._sources.items()}
        if len(self._reverse) != len(config["cameras"]):
            raise ValueError("Research fusion needs unique camera IDs and serial numbers")
        joint_rgb = config.get("frontend", {}).get("mode") == "rgb_multiview"
        if joint_rgb:
            if RGB_RIG_SOURCE in self._sources or config.get("measurement_covariance") is not None:
                raise ValueError("Joint RGB measurements require a distinct source and their own covariance")
            self._sources[RGB_RIG_SOURCE] = "rgb_rig/triangulation"
            self._reverse[self._sources[RGB_RIG_SOURCE]] = RGB_RIG_SOURCE
        bus = Bus()
        fusion = cfg.fusion
        self._queue = bus.subscribe(fusion.topic_fused)
        self._manager = Manager(bus, asyncio.get_running_loop(), cfg)
        self._manager.configure_runtime(offline_replay=False)
        self._lookup = config.get("research_pose_lookup", "per_key")
        if self._lookup not in ("per_key", "full"):
            raise ValueError("Unknown research_pose_lookup")
        self._rot_var = fusion.seg3d_rot_sigma ** 2
        self._calibration = (CentroidCalibration(config, self._rot_var)
                             if config.get("measurement_covariance") is not None else None)
        self.manifest = dict(source=str(root / "managers/fusion_manager.py"), gtsam=str(gtsam_path),
                             measurement_covariance=self._calibration.manifest if self._calibration else None,
                             offline_replay=False, world_frame="workcell_z_up", pose_lookup=self._lookup,
                             position_route="seg3d; neutral internal rotation, no orientation output",
                             sensors=dict(self._sources),
                             **{k: getattr(fusion, k) for k in (
                                 "enable_revisable_consensus", "enable_world_revision_checkpoint",
                                 "use_adaptive_covariance", "enable_temporal_factors",
                                 "enable_time_compensation", "sync_window_s", "innovation_gate_trans_m",
                                 "seg3d_trans_sigma", "seg3d_rot_sigma")})
        if joint_rgb:
            self.manifest.update(joint_measurement_source=self._sources[RGB_RIG_SOURCE],
                position_route="One world centroid per independent RGB intersection; component cameras supply rays")
        if joint_rgb and config["frontend"].get("parallel_depth"):
            # _load has verified the paths of these exact native modules.
            from managers.fusion_manager import Observation, QualityScorer
            self._observation = Observation
            self._rig_quality = QualityScorer(fusion)
            self.manifest.update(
                position_route="One exclusive RGB or RGB-D centroid per object",
                rig_selection=dict(scorer="QualityScorer.compute_gamma", q_area="measurement quality",
                                   q_fit=1., q_time=1., timing="separate exposure gates",
                                   cost="trace(C_xyz / gamma)", w_area=fusion.w_area,
                                   min_scale=fusion.covariance_min_scale, max_scale=fusion.covariance_max_scale))

    def score_centroid(self, item):
        """Compute spatial uncertainty once, before comparing correlated options.

        Explicit covariance is final in the original graph. Capture age and
        synchronization are gated independently, not part of spatial fit.
        """
        sensor = item["sensors"][0] if item.get("measurement_source") == "single_rgbd" else RGB_RIG_SOURCE
        q = float(item["quality"])
        cov = np.asarray(item["covariance_m2"], float)
        if (not 0 <= q <= 1 or cov.shape != (3, 3) or not np.isfinite(cov).all()
                or np.max(np.abs(cov-cov.T)) > 1e-12 or np.linalg.eigvalsh(cov)[0] <= 0):
            raise ValueError("Invalid centroid quality or covariance")
        # This temporary input is only for the native quality function.
        # _message supplies actual timestamps and sync group to the graph.
        obs = self._observation(0, self._sources[sensor], "world", item["position"], q_area=q)
        gamma = self._rig_quality.compute_gamma(obs)
        effective = cov / gamma
        return dict(item, covariance_m2=effective.tolist(),
                    quality_decision=dict(gamma=gamma, trace_m2=float(effective.trace())))

    def _message(self, group, name, sensor, view):
        obs = PoseObservation(self._sources[sensor], "workcell_z_up", view["observed_at_s"],
                              view["position"], view["quality"], view.get("rotation_xyzw"),
                              view.get("covariance"))
        host = float(view["received_at_s"])
        if not math.isfinite(host):
            raise ValueError("Non-finite camera receive timestamp")
        if obs.rotation_xyzw is not None:
            return obs.to_detection(object_name=name, sync_group=group, world_frame=obs.frame_id,
                                    received_at_s=host, factory=self._detection,
                                    detector=view.get("detector", "seg3d"))
        # The original centroid detector encodes points as Pose3 with weak rotation.
        pose = np.eye(4)
        pose[:3, 3] = obs.position_m
        covariance = None
        if obs.covariance is not None:
            covariance = np.eye(6) * self._rot_var
            covariance[3:, 3:] = obs.covariance
        detector = (self._calibration.detectors[sensor]
                    if self._calibration is not None and covariance is None else "seg3d")
        return self._detection(t_host=host, capture_time=obs.observed_at_s, sync_group=group,
                               source=f"{obs.sensor_id}/seg3d/{name}", detector=detector,
                               object_name=name, sensor_type="world", pose_world=pose,
                               score=obs.quality, covariance=covariance)

    async def solve(self, group, objects):
        if isinstance(group, bool) or not isinstance(group, int) or group < 0:
            raise ValueError("Expected nonnegative integer sync group")
        results = {}
        for obj in objects:
            name, views = obj["name"], obj["views"]
            if name not in self._manager._gtsam_instances and views:
                # Limit this change to the instance we own. No class/global edits,
                # window resets, altered factors, or truncated temporal history.
                system = self._manager._get_system(name)
                if self._lookup == "per_key":
                    system.current_values = lambda system=system: _PoseValues(system.isam)
                if self._calibration is not None:
                    self._calibration.install(system.quality)
            measured = {v.get("rotation_xyzw") is not None for v in views.values()}
            if len(measured) > 1:
                raise ValueError("Cannot mix centroid and full pose views for one object")
            final = None
            for sensor, view in sorted(views.items()):
                msg = self._message(group, name, sensor, view)
                step = await self._manager._on_pose_message(msg)
                if step is None:
                    continue
                await self._manager._update_and_publish(*step)
                if self._queue.qsize() != 1:
                    raise RuntimeError("Missing or duplicate original fusion publication")
                final = self._queue.get_nowait()
                if final["sync_group"] != group or final["object_name"] != name:
                    raise RuntimeError("Original fusion publication has wrong group or handle")
            if final is None or final.get("prediction_only") or not final["active_sensors"]:
                continue
            sensors = sorted(self._reverse[key] for key in final["active_sensors"])
            integrity = final["integrity"]
            if len(sensors) != integrity["support_count"] or not set(sensors) <= views.keys():
                raise RuntimeError("Invalid source attribution from original fusion")
            pose = np.asarray(final["T"], float)
            if pose.shape != (4, 4) or not np.isfinite(pose).all() or integrity["health"] == "Unsafe":
                continue
            rotation = pose[:3, :3]
            covariance = None
            if final.get("covariance") is not None:
                body = np.asarray(final["covariance"], float)
                if body.shape == (6, 6) and np.isfinite(body).all():
                    covariance = (rotation @ body[3:, 3:] @ rotation.T).tolist()
            result = dict(position=pose[:3, 3].tolist(), sensors=sensors,
                          health=integrity["health"], covariance=covariance)
            if measured == {True}:
                result["rotation_xyzw"] = Rotation.from_matrix(rotation).as_quat().tolist()
            results[name] = result
        return results
