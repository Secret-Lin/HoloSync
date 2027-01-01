"""Open four-finger tip geometry. The configured RDK TCP stays unchanged."""
from dataclasses import dataclass
import math

from .station_init import DEFAULT_STATION, read_json
from .workcell_registration import measurement_digest
from .spatial import rotate


DEFAULT_HEIGHT = DEFAULT_STATION.with_suffix(".registrations") / "rizon-grasp-height.json"


def height_binding(ref, table, geometry):
    """Only the plane survey is relevant here, not the position of any cube."""
    return dict(robot_serial=ref["robot_serial"], tool_id=ref["tool_id"],
                elements_tool=ref["elements_tool"], ots_reference_id=ref["ots_reference_id"],
                handeye_source_sha256=ref["handeye_source_sha256"],
                configured_tcp_in_flange_m_xyzw=list(ref["position_in_flange"])+list(ref["rotation_in_flange"]),
                cube_side_mm=ref["cube_side_mm"], gripper_geometry=geometry,
                plane_sha256=measurement_digest([table["normal_ots"], table["points_ots_mm"][:3]]))


@dataclass(frozen=True)
class GraspHeight:
    contact_mm: float
    extension_mm: float
    source_capture: str
    raise_mm: float = 0.
    window_mm = 1.0

    def __post_init__(self):
        if (not all(type(x) in (int, float) and math.isfinite(x)
                    for x in (self.contact_mm, self.extension_mm, self.raise_mm))
                or self.raise_mm < 0.
                or self.extension_mm <= 0 or abs(self.contact_mm-self.extension_mm) > self.window_mm
                or self.contact_mm <= 0
                or not isinstance(self.source_capture, str) or not self.source_capture.strip()):
            raise ValueError("Invalid or inconsistent four-finger contact reference and open tip extension")

    @property
    def target_mm(self):
        # Both numbers describe the same open tool. Do not stack the offsets.
        return max(self.contact_mm, self.extension_mm) + self.raise_mm

    @property
    def descent_target_mm(self):
        # On raised approaches, leave room for downward settling inside the
        # existing band. Never lower the nominal target or change the return.
        if self.raise_mm == 0.:
            return self.target_mm
        return max(self.target_mm, self.extension_mm + self.raise_mm + .75*self.window_mm)

    @property
    def tip_window_mm(self):
        return self.raise_mm, self.raise_mm + self.window_mm

    def tip_offset(self, tcp_rotation_ots):
        return rotate(tcp_rotation_ots, [0., 0., self.extension_mm])

    def in_window(self, table_mm, tip_mm):
        # One-sided window above the nominal tip plane. The model does not
        # measure pressure or the gap at each of the four individual fingers.
        low,high = self.tip_window_mm
        return table_mm >= self.extension_mm + low and low <= tip_mm <= high

    def descent_mm(self, table_mm, tip_mm):
        remaining = table_mm - self.descent_target_mm
        if table_mm < self.extension_mm + self.raise_mm or tip_mm < self.raise_mm:
            raise ValueError("Below four-finger closing window")
        if self.in_window(table_mm, tip_mm):
            return 0.
        if remaining <= 0.:
            raise ValueError("Open tip outside closing window at grasp target. Check orientation")
        # Keep the last approach short. Never step past the descent target.
        return min(remaining, 3. if remaining <= 15. else 10.)


def load_grasp_height(ref, table, geometry, path=DEFAULT_HEIGHT):
    data = read_json(path)
    digest = data.pop("sha256", None)
    if digest != measurement_digest(data):
        raise ValueError("Grasp height configuration checksum mismatch")
    legacy = data.get("kind") == "four_finger_grasp_height_v2"
    if ((not legacy and data.get("kind") != "four_finger_grasp_height_v3")
            or (legacy and "grasp_raise_mm" in data)
            or data.get("frame") != "surveyed_table_normal_mm"
            or data.get("extension_axis") != "tcp_positive_z" or "clearance_mm" in data
            or data.get("closing_tip_motion") != "upward"
            or ref.get("kind") != "configured_tcp" or ref.get("position_units") != "m"
            or geometry.get("kind") != "four_finger"
            or table["side_mm"] != ref["cube_side_mm"]
            or data.get("binding") != height_binding(ref, table, geometry)):
        raise ValueError("Grasp height does not match the tool, table or registration")
    profile = GraspHeight(data.get("open_tip_contact_tcp_above_table_mm"),
                          data.get("open_tip_extension_mm"), data.get("source_capture"),
                          0. if legacy else data.get("grasp_raise_mm"))
    # Compare the physical open-tip plane, not the offset control TCP, to the cube top.
    if profile.tip_window_mm[1] >= table["side_mm"]:
        raise ValueError("Four-finger closing window exceeds cube height")
    return profile
