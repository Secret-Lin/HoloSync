"""World reference metadata without changing the Z-up task-plane geometry model."""
from copy import deepcopy
import json
from pathlib import Path

from .spatial import RigidTransform
from .workcell_registration import revalidate_report


def validate_ots_reference(value, base_dir=None):
    value = deepcopy(value if value is not None else {"mode": "ots", "frame_id": "ots_world"})
    if not isinstance(value, dict) or value.get("mode") != "ots" or value.get("frame_id") != "ots_world":
        raise ValueError("Laboratory world_reference requires mode=ots and frame_id=ots_world")
    # Cached/manual transform fields are not calibration evidence.
    value.pop("ots_from_workcell", None)
    value.pop("calibration_id", None)
    path = value.get("workcell_registration_report")
    if path is None:
        value["transform_available"] = False
        return value
    if not isinstance(path, str) or not path.strip():
        raise ValueError("workcell_registration_report must be a measured report path or null")
    path = Path(path)
    if not path.is_absolute():
        path = Path(base_dir or ".") / path
    report = revalidate_report(json.loads(path.read_text(encoding="utf-8-sig")))
    if report["quality_status"] != "accepted":
        raise ValueError("OTS world positions require an accepted measured workcell registration")
    value.update(workcell_registration_report=str(path.resolve()), transform_available=True,
                 ots_from_workcell=report["ots_from_workcell"], calibration_id=report["calibration_id"])
    return value


def project_snapshot_to_ots(snapshot, reference):
    """Keep task coordinates explicit; add only independently mapped world_position."""
    result = deepcopy(snapshot)
    context = {"mode": "ots", "frame_id": "ots_world", "units": "m",
               "coordinate_convention": "right_handed_y_up", "transform_available": False}
    result["world_context"] = context
    result["task_frame_id"] = result["frame_id"]
    result["task_mode"] = "color_stacking"
    result["placement_configured"] = True
    for track in result["tracks"]:
        track.pop("world_position", None)
    if not reference or not reference.get("transform_available"):
        return result
    if result["frame_id"] != "workcell_z_up":
        raise ValueError("Only explicit Z-up workcell positions can use the workcell-to-OTS bridge")
    transform = reference["ots_from_workcell"]
    mapping = RigidTransform(transform["position"], transform["rotation"])
    for track in result["tracks"]:
        track["world_position"] = list(mapping.point(track["position"]))
    context.update(transform_available=True, calibration_id=reference["calibration_id"])
    return result
