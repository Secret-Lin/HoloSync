"""Read-only Quest preview for a deliberately selected, unaccepted mount."""
from pathlib import Path

import numpy as np

from .quest_stack_evidence import point
from .quest_stack_pose import DEFAULT_CONFIG, QuestStackPose, _registered_workcell
from .spatial import RigidTransform
from .station_headset import _check_pose, _context, _match_context, _read


PREVIEW_CONFIG = DEFAULT_CONFIG.with_name("quest_stack_pose.preview.json")
PREVIEW_CUBES = 12


class PreviewPose(QuestStackPose):
    """A candidate binding never goes through the production mount file or its writer."""

    def __init__(self, config_path, station):
        path = Path(config_path)
        selection = _read(path)
        if selection.get("kind") != "quest_sensor_preview" or selection.get("schema_version") != 1:
            raise ValueError("Expected a separate Quest sensor preview selection")
        report_path = (path.parent / selection["report"]).resolve()
        report = _read(report_path)
        folder = report_path.parent
        session = folder.parents[3]
        meta = _read(session / "session.json")
        candidate = _read(folder / "candidate_transforms.json")
        quality = report["quality"]
        if (report["calibration_id"] != selection["calibration_id"] or folder.name != report["calibration_id"]
                or folder.parent.name != report["local_world_id"]
                or folder.parents[1].name != report["device_id"] or folder.parents[2].name != "calibration_v2"
                or Path(report["session"]).resolve() != session
                or meta["kind"] != "quest_stack_capture" or not meta.get("capture_finished_utc")
                or list(_read(session/"devices/index.json")) != [report["device_id"]]
                or report["result"] != "CALIBRATION_REJECTED" or quality["status"] != "rejected"
                or not quality["issues"] or any("rotation RMS exceeds" not in s for s in quality["issues"])
                or report["method"] != "stationary" or report["pose_time_semantics"] != "query_time_only"
                or candidate["quality"] != quality or candidate["device_from_marker"] != report["device_from_marker"]
                or candidate["device_from_marker"] != selection["device_from_marker"]):
            raise ValueError("Candidate does not match the selected Quest calibration and capture")
        self.spec = dict(meta, device_id=report["device_id"], calibration_id=report["calibration_id"],
                         pose_frame_id="unity_center_eye")
        context = _context(self.spec)
        _match_context(report, context)
        if (station["frame"] != "ots_world" or station["position_units"] != "m"
                or context["motive_axis_map"] != "x,y,z" or context["motive_unit_scale_to_m"] != 1.
                or meta["station_id"] != station["station_id"]
                or meta["workcell_calibration_id"] != station["calibration_id"]
                or not report["ots_reference_id"] == meta["ots_reference_id"] == station["world_reference_id"]):
            raise ValueError("Candidate and active OTS workcell differ")
        _check_pose(candidate["device_from_marker"], "device_from_marker")
        self._configure(RigidTransform(**candidate["device_from_marker"]),
                        _registered_workcell(self.spec,session,station))


def preview_layout(station, cfg):
    # Stack9's observation adapter expects four reference locations. Use the
    # measured board corners only as bookkeeping. They are never goals or AR targets.
    ref = cfg["world_reference"]
    report = _read(Path(ref["workcell_registration_report"]))
    measurement = report["source_measurements"]
    if (not ref["transform_available"] or ref["calibration_id"] != station["calibration_id"]
            or report["calibration_id"] != station["calibration_id"]
            or measurement["ots_reference_id"] != station["world_reference_id"]):
        raise ValueError("Preview camera and current workcell differ")
    scale = {"mm":.001, "m":1.}[measurement["ots_units"]]
    points = {p["id"]:p["ots"] for p in measurement["points"]}
    sites = [dict(id=name,surface_center_xyz=(np.asarray(points[name])*scale).tolist())
             for name in ("F01","F02","F03","F04")]
    normal = RigidTransform(**ref["ots_from_workcell"])
    up = np.asarray(normal.point([0.,0.,1.])) - normal.position
    return dict(station, cube_side_m=cfg["cube_size_m"], table_normal_xyz=up.tolist(),
                sites=sites, layers_bottom_to_top=["red","green","blue"],
                observation_tolerance_m=dict(planar=.010,height=.009), layout_kind="sensor_preview")


def survey_preview(path, station):
    """Load only reviewed, inactive, single-QR site geometry from this OTS revision."""
    from .rgb_stack9 import load_layout
    from .workcell_registration import measurement_digest
    layout = load_layout(path)
    review = _read(Path(path).with_name("geometry.json"))
    if (layout.get("layout_kind") != "survey_preview" or layout.get("motion_authorized") is not False
            or review.get("motion_authorized") is not False or review.get("issues") != []
            or review.get("profile_digest") != measurement_digest(layout)
            or [s["id"] for s in layout["sites"]] != ["S1","S2","S3","S4"]
            or any(layout.get(k) != station[k] for k in ("station_id","world_reference_id","calibration_id"))):
        raise ValueError("Survey does not match the camera review or current OTS registration")
    return layout


def preview_targets(op, transform, evidence):
    """Show explicit surveyed diagnostics or one source of fresh observations."""
    if getattr(op, "layout", {}).get("layout_kind") == "survey_preview":
        from .quest_stack_evidence import marker_targets
        return marker_targets(op.layout, "SENSORS", {}, None, transform)
    local = np.linalg.inv(transform)
    if op.preview_fixed:
        import time
        frames = op.recent()
        if not frames:
            return []
        row = frames[-1]
        stamp = row.get("observed_at_s")
        if (row.get("frame_id") != op.layout["frame"] or row.get("calibration_id") != op.layout["calibration_id"]
                or stamp is None or not 0 <= time.monotonic()-stamp <= min(.2,op.fusion["scene_max_age_s"])):
            return []
        items = [(t["object_id"],t["color"],np.asarray(t["xyz_mm"])*.001) for t in row["tracks"]
                 if t.get("visible",True) and t.get("evidence") != "held_obstacle"]
    else:
        items = [("Q"+str(i),t["color"],t["position_ots_m"])
                 for i,t in enumerate((evidence or {}).get("observations",[]),1)
                 if t["quality"] >= op.fusion["quality_threshold"] and t["status"] != "ambiguous"]
    return [dict(site=label, color=color, layer=0, position=point(local,xyz).tolist())
            for label,color,xyz in items[:PREVIEW_CUBES]]
