"""Validate same-read flange/TCP feedback. Never apply these tool records."""
from datetime import datetime, timezone
import math
import re

from .rizon_ots_session import SERIAL
from .rizon_sampling import _angle, stable, summarize
from .spatial import RigidTransform


COUNT = 20
OFFSET_LIMITS = {"max_mm": 0.1, "max_deg": 0.05}
STATUS = re.compile(
    r"source=(fixture|rdk) serial=(.+?) software=(.+?) dof=7 sample=(\d+)"
    r"( connected=true fault=(?:true|false) operational=(?:true|false)"
    r" busy=(?:true|false) estop_released=(?:true|false))? tcp_identity=false"
)


def configured_reference(binding, fit, config):
    """Use the historical record for identities and cube size only. Never reuse its centre."""
    if (not isinstance(config, dict) or config.get("robot_serial") != binding["robot_serial"]
            or config.get("tool_id") != binding["tool_id"] or not config.get("elements_tool")):
        raise ValueError("Missing or mismatched robot.configured_tcp for this robot and tool")
    xyz, q = config.get("position_mm"), config.get("rotation_xyzw")
    if (not isinstance(xyz, list) or len(xyz) != 3 or not isinstance(q, list) or len(q) != 4
            or not all(type(x) in (float, int) and math.isfinite(x) for x in xyz+q)
            or xyz[2] <= 0 or abs(math.hypot(*q)-1.) > 1.e-6
            or _angle(q, (0., 0., 0., 1.)) > 1.e-5):
        raise ValueError("Expected a nonzero tool along flange +Z and aligned TCP axes (mm, xyzw)")
    point = [x/1000. for x in xyz]
    mount = RigidTransform(**fit["flange_from_marker"])
    ref = {key: binding[key] for key in ("robot_serial", "tool_id", "ots_reference_id",
           "marker_name", "rigid_body_id", "model_hash", "handeye_source_sha256",
           "cube_side_mm", "capture_id")}
    return dict(ref, kind="configured_tcp", elements_tool=config["elements_tool"],
                position_units="m", position_in_flange=point, rotation_in_flange=q,
                position_in_marker=list(mount.inverse().point(point)),
                physical_grasp_verified=False, handeye_status=fit["quality_status"])


def verify_tcp(ref, measured):
    """Check the tool transform itself, independently of world pose and motion tolerances."""
    if ref.get("kind") != "configured_tcp":
        raise ValueError("Expected configured TCP reference")
    mm = 1000.*math.dist(measured.position, ref["position_in_flange"])
    deg = _angle(measured.rotation, ref["rotation_in_flange"])
    if (math.hypot(*measured.position) <= 1.e-6 or mm > OFFSET_LIMITS["max_mm"]
            or deg > OFFSET_LIMITS["max_deg"]):
        raise ValueError(f"Active TCP mismatch: {mm:.4f} mm, {deg:.4f} deg. "
                         "Check the active Elements tool and station configured_tcp")


def _pose(fields):
    v = list(map(float, fields))
    if (len(v) != 7 or not all(map(math.isfinite, v))
            or not 1e-6 < math.hypot(*v[:3]) < 3 or abs(math.hypot(*v[3:]) - 1) > .001):
        raise ValueError("Uninitialized or invalid measured pose; check metres and xyzw")
    return {"position": v[:3], "rotation": v[3:]}


def make_record(text, tool_id, *, fixture):
    """No tool lookup in RDK 0.8. The user identifies the mounted tool."""
    if not isinstance(tool_id, str) or not tool_id.strip() or not tool_id.isprintable():
        raise ValueError("A nonempty, printable tool ID is required")
    source = "fixture" if fixture else "rdk"
    expected = "OFFLINE_FIXTURE" if fixture else SERIAL
    samples, pending, software = [], None, None
    for line in text.splitlines():
        if line.startswith("source="):
            match = STATUS.fullmatch(line)
            if pending is not None or not match:
                raise ValueError("Missing pair, uninitialized TCP, or malformed controller status")
            origin, serial, version, seq, flags = match.groups()
            if (origin != source or serial != expected or bool(flags) == fixture
                    or (software is not None and version != software)):
                raise ValueError("Unexpected robot identity or source")
            if int(seq) != len(samples) + 1:
                raise ValueError("Missing or repeated status sequence")
            software = version
            pending = line
        elif line.startswith("TCP_PAIR"):
            fields = line.split()
            if not pending or len(fields) != 17 or fields[0] != "TCP_PAIR":
                raise ValueError("Missing status or malformed TCP_PAIR")
            seq, stamp = map(int, fields[1:3])
            if (seq != len(samples) + 1 or stamp <= 0
                    or (samples and stamp <= samples[-1]["guest_read_time_ns"])):
                raise ValueError("Invalid pair sequence or non-increasing guest read time")
            flange, tcp = _pose(fields[3:10]), _pose(fields[10:17])
            offset = RigidTransform(**flange).inverse().compose(RigidTransform(**tcp))
            samples.append(dict(seq=seq, guest_read_time_ns=stamp, raw_status=pending,
                                T_base_flange=flange, T_base_tcp=tcp,
                                T_flange_tcp=dict(position=list(offset.position), rotation=list(offset.rotation))))
            pending = None
    if pending or len(samples) != COUNT:
        raise ValueError(f"Expected exactly {COUNT} complete flange/TCP pairs")
    statistics = {}
    for key in ("T_base_flange", "T_base_tcp"):
        _, statistics[key] = summarize([s[key] for s in samples])
        if not stable(statistics[key]):
            raise ValueError(f"Expected stationary feedback for {key}")
    average, stats = summarize([s["T_flange_tcp"] for s in samples])
    statistics["T_flange_tcp"] = stats
    if any(stats[k] > limit for k, limit in OFFSET_LIMITS.items()):
        raise ValueError("Inconsistent flange-to-TCP offset across samples")
    identity = (math.hypot(*average["position"]) <= 1e-6
                and math.hypot(*average["rotation"][:3]) <= 1e-6)
    status = "offline fixture only" if fixture else "controller configuration only"
    return dict(schema_version=1, source=source, robot_serial=serial, software_version=software,
                tool_id=tool_id.strip(), tool_id_source="operator_label",
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                timestamp_basis="guest read time, not controller acquisition time",
                units="m", quaternion_order="xyzw", source_frame="rizon_tcp", target_frame="rizon_flange",
                T_flange_tcp=average, identity_offset=identity, status=status, physical_grasp_verified=False,
                applied=False, sample_count=len(samples), statistics=statistics,
                offset_limits=OFFSET_LIMITS, samples=samples, raw_output=text,
                warnings=(["Identity offset: configured TCP coincides with the flange."] if identity else [])
                + ["Physical grasp center unverified. Do not use for grasping."])
