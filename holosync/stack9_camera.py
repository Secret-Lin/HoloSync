"""Station01 three-camera RGB-D observation with its saved world-frame registration."""
import asyncio
from hashlib import sha256
import json
import math
from pathlib import Path

from .color_sort_hardware import HardwareCollaborationServer, board_options, camera_loop, frontend_options, full_view_frontend
from .measurement_covariance import CentroidCalibration
from .stack9_console import route_fusion_output
from .world_reference import validate_ots_reference


DATA = Path(__file__).resolve().parents[1] / "artifacts" / "cube_fusion_ots"
RIG = DATA / "frontend_benchmark_20261208" / "rig.json"
COV = DATA / "three_camera_cov_20261208" / "depth_fast_cov.json"
ACTIVE = DATA.parents[1] / "configs/station.local.registrations/realsense-observer.json"
RGB_RESOLUTIONS = {"848x480": (848, 480), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}


def configuration(rig_path=None, covariance_path=None, *, stacked_cubes=True, full_view=None, frontend_mode=None,
                  rgb_resolution=None, layout=None, parallel_depth=False):
    """Live towers use RGB triangulation. D1 and explicit archives retain their measured-depth route."""
    binding = None
    rig_record = None
    use_station_pair = rig_path is None and covariance_path is None
    if frontend_mode is None:
        frontend_mode = "rgb_multiview" if stacked_cubes and use_station_pair else "rgbd_supported"
    if frontend_mode not in ("rgb_multiview", "rgbd_supported"):
        raise ValueError("Unknown station camera frontend")
    if type(parallel_depth) is not bool or parallel_depth and frontend_mode != "rgb_multiview":
        raise ValueError("Parallel depth is an option for rgb_multiview only")
    if rgb_resolution is not None and (frontend_mode != "rgb_multiview" or rgb_resolution not in RGB_RESOLUTIONS):
        raise ValueError("Select a supported RGB resolution for the rgb_multiview frontend")
    rgb_size = RGB_RESOLUTIONS[rgb_resolution or "848x480"]
    if full_view is None:
        full_view = use_station_pair
    if use_station_pair:
        if ACTIVE.is_file():
            binding = json.loads(ACTIVE.read_text(encoding="utf-8-sig"))
            if binding.get("schema_version") != 1:
                raise ValueError("Unknown active RealSense observer calibration")
            rig_record = (binding.get("rgb_rig", binding["rig"])
                          if frontend_mode == "rgb_multiview" else binding["rig"])
            rig_path = ACTIVE.parent / rig_record["path"]
            covariance_path = ACTIVE.parent / binding["covariance"]["path"]
        else:
            # Older installations use their original observer rig until first registered here.
            rig_path, covariance_path = RIG, COV
    elif rig_path is None or (frontend_mode != "rgb_multiview" and covariance_path is None):
        raise ValueError("An archived RGB-D rig and its covariance must be selected together")
    rig_path = Path(rig_path)
    raw_rig = rig_path.read_bytes()
    if rig_record is not None and rig_record["sha256"] != sha256(raw_rig).hexdigest():
        raise ValueError("Active RealSense rig checksum mismatch")
    rig = json.loads(raw_rig.decode("utf-8-sig"))
    cfg = rig["config"]
    cameras = cfg["cameras"]
    if (cfg["frame_id"] != "workcell_z_up" or cfg["robot_mode"] != "observer_only" or cfg["targets"]
            or len(cameras) != 3 or len({c["serial"] for c in cameras}) != 3
            or len({c["sensor_id"] for c in cameras}) != 3):
        raise ValueError("Expected three distinct observer cameras in the target-free station01 rig")
    # This report contains static registration points, not the cube layout for this run.
    reference = validate_ots_reference(cfg["world_reference"], rig_path.parent)
    if (not reference["transform_available"] or
            any(reference[key] != rig["reference"][key] for key in ("calibration_id", "ots_from_workcell"))):
        raise ValueError("Camera rig and saved workcell-to-OTS registration differ")
    frontend = full_view_frontend(rig["frontend"]) if full_view else rig["frontend"]
    cfg.update(world_reference=reference, fusion_backend="research", research_pose_lookup="per_key",
               observer_rig_path=str(rig_path.resolve()))
    if frontend_mode == "rgb_multiview":
        # A surveyed table may support a partial view. No stack positions,
        # layer order, reference detections or expected counts go to the detector.
        cfg["frontend"] = dict(mode=frontend_mode)
        if parallel_depth:
            cfg["frontend"]["parallel_depth"] = True
        if layout is not None:
            from .cube_multiview import table_plane_from_layout
            if (layout["calibration_id"] != reference["calibration_id"]
                    or not math.isclose(layout["cube_side_m"], cfg["cube_size_m"], abs_tol=1e-9)):
                raise ValueError("Stack layout and registered camera reference differ")
            cfg["frontend"]["table_plane"] = table_plane_from_layout(layout, reference["ots_from_workcell"])
        cfg.pop("measurement_covariance", None)
    else:
        cfg["frontend"] = dict(frontend, mode=frontend_mode, fast_color=True)
        cfg["measurement_covariance"] = str(Path(covariance_path).resolve())
    if stacked_cubes:
        # Partial side silhouettes give different camera centers for a single
        # occluded cube. Keep this same-color, cross-view gate below half an edge.
        cfg["fusion"]["fusion_radius_m"] = min(.014, .49 * cfg["cube_size_m"])
    for spec in cameras:
        record = spec["calibration"]
        raw_mount = (rig_path.parent / record["report_path"]).read_bytes()
        if "report_sha256" in record and sha256(raw_mount).hexdigest() != record["report_sha256"]:
            raise ValueError(f"{spec['sensor_id']}: registration report checksum mismatch")
        mount = json.loads(raw_mount.decode("utf-8-sig"))
        if (mount.get("sensor_id") != spec["sensor_id"] or mount.get("serial") != spec["serial"]
                or mount.get("workcell_calibration_id") != reference["calibration_id"]
                or mount.get("T_workcell_depth") != spec["T_workcell_camera"]):
            raise ValueError(f"{spec['sensor_id']}: registration report and selected rig differ")
        spec.update(color_profile=[*rgb_size, 30], depth_profile=[640, 360, 30])
    cfg["acquisition"].update(process_hz=30., save_rgbd=False, pipelined=True, low_latency=True,
                              shared_process=False)
    board_options(cfg)
    frontend_options(cfg)
    if frontend_mode == "rgbd_supported":
        covariance_hash = CentroidCalibration(cfg, rotation_variance=1.).manifest["sha256"]
    elif binding:
        covariance_hash = sha256(Path(covariance_path).read_bytes()).hexdigest()
    if binding and binding["covariance"]["sha256"] != covariance_hash:
        raise ValueError("Active RealSense covariance checksum mismatch")
    return cfg


class _SnapshotSink:
    def __init__(self, on_snapshot, on_event=None):
        self.on_snapshot = on_snapshot
        self.on_event = on_event

    def write(self, kind, **event):
        if kind == "backend_snapshot":
            self.on_snapshot(event["snapshot"])
        elif self.on_event is not None:
            self.on_event(kind, event)


async def observe(cfg, on_snapshot, *, duration=None, on_event=None, cohort_stream=None, fusion_after=None):
    """Publish live and expired scene snapshots locally, without starting a network service."""
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Camera observation duration must be positive")
    sink = _SnapshotSink(on_snapshot, on_event)
    app = HardwareCollaborationServer(cfg, sink)
    async def acquire():
        with route_fusion_output(cohort_stream):
            await camera_loop(app, cfg, sink, stop_after_s=duration,
                              cohort_stream=cohort_stream, fusion_after=fusion_after)

    acquisition = asyncio.create_task(acquire())
    heartbeat = asyncio.create_task(app.watch_tasks())
    try:
        done, _ = await asyncio.wait((acquisition, heartbeat), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            await task
    finally:
        for task in (acquisition, heartbeat):
            task.cancel()
        await asyncio.gather(acquisition, heartbeat, return_exceptions=True)
