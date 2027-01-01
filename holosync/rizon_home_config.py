"""A station-local TCP pose in the robot base. Loading it never starts a session."""
import math

from .rizon_home import PICK_BASE_RADIUS_MM
from .rizon_tcp import verify_tcp
from .spatial import RigidTransform
from .station_init import DEFAULT_STATION, read_json
from .workcell_registration import measurement_digest


DEFAULT_HOME = DEFAULT_STATION.with_suffix(".registrations") / "rizon-home.json"


def _pose(values):
    if (not isinstance(values, list) or len(values) != 7
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or abs(math.hypot(*values[3:]) - 1.) > 1.e-6):
        raise ValueError("Invalid Home pose, expected metres and a unit xyzw quaternion")
    return RigidTransform(values[:3], values[3:])


def load_home(ref, path=None):
    """Check the archive binding offline. Workspace and live TCP checks remain separate."""
    data = read_json(DEFAULT_HOME if path is None else path)
    checksum = data.pop("sha256", None)
    if checksum != measurement_digest(data):
        raise ValueError("Home configuration checksum mismatch")
    if (type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or data.get("kind") != "three_pick_home_tcp" or data.get("frame") != "rizon_base"
            or data.get("position_units") != "m" or data.get("quaternion_order") != "xyzw"):
        raise ValueError("Invalid Home schema, base frame or units")
    if (not isinstance(ref, dict) or ref.get("kind") != "configured_tcp"
            or ref.get("position_units") != "m"
            or any(not isinstance(data.get(k), str) or not data[k].strip() or data[k] != ref.get(k)
                   for k in ("robot_serial", "tool_id", "elements_tool"))):
        raise ValueError("Home belongs to a different robot or configured tool")
    configured = _pose(data.get("configured_tcp_in_flange_m_xyzw"))
    if (list(configured.position) != ref.get("position_in_flange")
            or data["configured_tcp_in_flange_m_xyzw"][3:] != ref.get("rotation_in_flange")):
        raise ValueError("Home TCP configuration changed")
    home = _pose(data.get("tcp_m_xyzw"))
    flange = _pose(data.get("flange_m_xyzw"))
    if not 1.e-6 < math.hypot(*home.position) <= PICK_BASE_RADIUS_MM / 1000.:
        raise ValueError(f"Home TCP outside the local test envelope (base radius up to {PICK_BASE_RADIUS_MM:g} mm)")
    verify_tcp(ref, flange.inverse().compose(home))
    return home
