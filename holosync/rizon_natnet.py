"""Frame-atomic Motive rigid bodies for Rizon and probe-based tool calibration.

Station 01 uses native right-handed Y-up Motive XYZ. NatNet positions are metres
and quaternion components are xyzw. Do not apply the Unity or workcell basis.
"""
from __future__ import annotations

import copy
from collections import deque
import ipaddress
import math
from pathlib import Path
import select
import struct
import sys
import threading
import time

from .ots_capture import QpcBridge
from .rizon_geometry import compare_geometry
from .rizon_model import model_digest
from .spatial import RigidTransform


def _sdk_client():
    vendor = Path(__file__).resolve().parents[1] / "vendor/NatNetSDK/PythonClient"
    sys.path.insert(0, str(vendor))
    try:
        from NatNetClient import NatNetClient
    finally:
        sys.path.remove(str(vendor))
    return NatNetClient()


class RizonNatNet:
    """Nonblocking latest(); never hold a good pose through loss of tracking."""

    def __init__(self, name="Rizon4_EE", rigid_body_id=None, server_ip="127.0.0.1",
                 client_ip="127.0.0.1", multicast=False):
        if not name and rigid_body_id is None:
            raise ValueError("Supply a Motive rigid body name or streaming ID")
        if rigid_body_id is not None and (type(rigid_body_id) is not int or rigid_body_id < 0):
            raise ValueError("Expected a nonnegative integer Motive streaming ID")
        self.name, self.rigid_body_id = name, rigid_body_id
        self._sdk = _sdk_client()
        self._sdk.set_server_address(str(ipaddress.IPv4Address(server_ip)))
        self._sdk.set_client_address(str(ipaddress.IPv4Address(client_ip)))
        self._sdk.set_use_multicast(multicast)
        if not multicast:
            # SDK 4.0 sample otherwise tries to join the multicast group even
            # in unicast mode. Loopback interfaces need no group membership.
            self._sdk.multicast_address = "255.255.255.255"
        self._sdk.set_print_level(0)
        self._clock = QpcBridge(enabled=server_ip == client_ip)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._bound = self._first_binding = self._row = None
        self._first_geometry = self._geometry = None
        self._last_frame = self._last_tick = -1
        self._last_received = None
        self._tracking_epoch = 0
        self._message = f"Waiting for Motive ServerInfo ({server_ip}, {'multicast' if multicast else 'unicast'})"

    def _publish(self, row, message):
        with self._lock:
            if row is None or row["pose"] is None:
                self._tracking_epoch += 1
            if row is not None:
                row["tracking_epoch"] = self._tracking_epoch
                self._record_row(row, message)
            self._row, self._message = row, message

    def _record_row(self, row, message):
        """Optional ordered delivery under the same lock as latest()."""

    def _invalidate_model(self):
        self._bound = None
        with self._lock:
            self._row = None
            self._clear_model_rows()

    def _clear_model_rows(self):
        """Discard buffered frames from the previous definition under the row lock."""

    def _frame_extras(self, row, data, captured):
        """Optional observations from this packet only, before publication."""

    def latest(self, *, blocking=True):
        """Return no sample on contention when used as a passive monitor."""
        if not self._lock.acquire(blocking=blocking):
            return None
        try:
            row = copy.deepcopy(self._row)
        finally:
            self._lock.release()
        if row is not None and time.monotonic() - row["time"] > .2:
            row["pose"] = None
            if "probe_pose" in row:
                row["probe_pose"] = None
            if "balls" in row:
                row.update(balls=[], ball_source="stale", tracking_issue="Stale Motive stream")
        return row

    def diagnostic(self):
        with self._lock:
            if self._row is not None and time.monotonic() - self._row["time"] > .2:
                return "Stale Motive stream (>200 ms since last new frame)"
            return self._message

    def _targets(self):
        return [("", self.name, self.rigid_body_id)]

    def _bind(self, bodies):
        definitions = [(b.sz_name.decode("utf-8") if isinstance(b.sz_name, bytes) else b.sz_name, b)
                       for b in bodies]
        self._invalidate_model()
        binding = {}
        geometry = {}
        for prefix, target, number in self._targets():
            auto_probe = prefix == "probe_" and target is None and number is None
            matches = [(name, b) for name, b in definitions
                       if (not target or name == target)
                       and (number is None or b.id_num == number)
                       and (not auto_probe or "probe" in name.casefold())]
            if len(matches) != 1 or sum(b.id_num == matches[0][1].id_num for _, b in definitions) != 1:
                found = ", ".join(f"{name}={b.id_num}" for name, b in definitions)
                label = "probe" if prefix else "body"
                self._publish(None, f"No unique Motive {label} {target!r} ID={number}; found {found[:500]}")
                return
            name, body = matches[0]
            if any(bound_id == body.id_num for _, bound_id, _ in binding.values()):
                self._publish(None, "Probe and gripper must have distinct Motive IDs")
                return
            geometry[prefix] = dict(parent=body.parent_id, origin=list(body.pos),
                                    points=[list(m.pos) for m in body.rb_marker_list])
            signature = model_digest(geometry[prefix])
            binding[prefix] = (name, body.id_num, signature)
        if self._first_binding is None:
            self._first_binding, self._first_geometry = binding, geometry
        else:
            try:
                for prefix, current in binding.items():
                    first = self._first_binding[prefix]
                    if first[:2] != current[:2]:
                        raise ValueError("name or ID changed")
                    if not prefix and len(self._first_geometry[prefix]["points"]) >= 3:
                        compare_geometry(self._first_geometry[prefix], geometry[prefix])
                    elif first != current:
                        raise ValueError("probe or incomplete model changed")
            except ValueError as exc:
                self._publish(None, f"Motive rigid body definition changed: {exc}")
                return
        self._bound, self._geometry = binding, geometry
        targets = " + ".join(f"{name} ID={n}" for name, n, _ in binding.values())
        self._publish(None, f"Waiting for {targets} frames")

    @staticmethod
    def _pose(bodies, name, body_id):
        matches = [b for b in bodies if b.id_num == body_id]
        if len(matches) != 1 or not matches[0].tracking_valid:
            raise ValueError(f"{name} ID={body_id} absent, duplicated or untracked")
        body = matches[0]
        try:
            if not .99 <= math.hypot(*body.rot) <= 1.01:
                raise ValueError("Invalid quaternion norm")
            pose = RigidTransform(body.pos, body.rot)
        except ValueError as exc:
            raise ValueError(f"{name} invalid position or quaternion") from exc
        return dict(position=list(pose.position), rotation=list(pose.rotation))

    def _frame(self, data, received, perf_received):
        suffix = data.suffix_data
        if suffix.tracked_models_changed:
            self._invalidate_model()
            self._publish(None, "Motive models changed; refreshing definitions")
        if self._bound is None:
            return
        frame = data.prefix_data.frame_number
        tick = suffix.stamp_camera_mid_exposure or suffix.stamp_transmit
        if frame <= self._last_frame or (tick and tick <= self._last_tick):
            return  # do not refresh the receipt time with old packets
        self._last_frame = frame
        if tick:
            self._last_tick = tick
        if self._last_received is not None and received - self._last_received > .2:
            self._tracking_epoch += 1
        self._last_received = received
        # Keep the monotonic domain for SSH pairing. On Windows Python 3.12
        # multiple packets can share a single GetTickCount64 reading.
        row = dict(time=received, host_receive_perf_s=perf_received,
                   frame=frame, motive_timestamp_s=suffix.timestamp,
                   exposure_ticks=suffix.stamp_camera_mid_exposure,
                   transmit_ticks=suffix.stamp_transmit)
        for prefix, (name, body_id, signature) in self._bound.items():
            row[prefix + "name"] = name
            row[prefix + "id" if prefix else "rigid_body_id"] = body_id
            row[prefix + "model_hash"] = signature
            if not prefix:
                row["model_geometry"] = copy.deepcopy(self._geometry[prefix])
            row[prefix + "pose"] = None
        captured = self._clock.to_host_time(tick)
        if captured is not None and not -.01 <= perf_received - captured <= .2:
            message = "Stale Motive exposure or different host clock"
        else:
            try:
                # Build all poses locally from this packet before publishing any of them.
                bodies = data.rigid_body_data.rigid_body_list
                poses = {prefix + "pose": self._pose(bodies, name, n)
                         for prefix, (name, n, _) in self._bound.items()}
                row.update(poses)
                targets = " + ".join(f"{name} ID={n}" for name, n, _ in self._bound.values())
                message = f"{targets} tracked, frame {frame}"
            except ValueError as exc:
                message = str(exc)
        self._frame_extras(row, data, captured)
        self._publish(row, message)

    def _packet(self, packet, received, perf_received):
        # The vendored 4.0 sample does not expose a ModelDef callback. Reuse its
        # complete-packet decoders instead of collecting partial body callbacks
        # (which also include skeleton bones) or scraping printed descriptions.
        sdk = self._sdk
        kind, size = struct.unpack_from("<HH", packet)
        payload = packet[4:4 + size]
        if len(payload) != size:
            raise ValueError("Truncated NatNet packet")
        args = (payload, size, sdk.get_major(), sdk.get_minor())
        if kind == sdk.NAT_SERVERINFO:
            sdk._NatNetClient__unpack_server_info(*args)
            if (sdk.get_major(), sdk.get_minor()) not in ((3, 0), (3, 1), (4, 0)):
                raise RuntimeError("Unsupported stream: use NatNet 4.0 for Motive 3.0.3")
            self._publish(None, "Waiting for Motive rigid body descriptions")
        elif sdk.get_major() and kind == sdk.NAT_MODELDEF:
            _, models = sdk._NatNetClient__unpack_data_descriptions(*args)
            self._bind(models.rigid_body_list)
        elif self._bound is not None and kind == sdk.NAT_FRAMEOFDATA:
            _, data = sdk._NatNetClient__unpack_mocap_data(*args)
            self._frame(data, received, perf_received)

    def _listen(self):
        sdk = self._sdk
        server = (sdk.server_ip_address, sdk.command_port)
        due = 0.
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= due:
                    if not sdk.get_major():
                        sdk.send_request(sdk.command_socket, sdk.NAT_CONNECT, "", server)
                    elif self._bound is None:
                        sdk.send_request(sdk.command_socket, sdk.NAT_REQUEST_MODELDEF, "", server)
                    elif not sdk.use_multicast:
                        sdk.send_keep_alive(sdk.command_socket, *server)
                    due = now + (.5 if self._bound is None else 1.)
                sockets = [sdk.command_socket, sdk.data_socket]
                for source in select.select(sockets, [], [], .05)[0]:
                    packet, address = source.recvfrom(65535)
                    if address[0] != server[0]:
                        continue
                    self._packet(packet, time.monotonic(), time.perf_counter())
        except Exception as exc:
            self._publish(None, f"NatNet receiver stopped: {exc}")

    def __enter__(self):
        if self._thread or self._stop.is_set():
            raise RuntimeError("Create a fresh NatNet receiver for each session")
        sdk = self._sdk
        try:
            sdk.data_socket = sdk._NatNetClient__create_data_socket(sdk.data_port)
            sdk.command_socket = sdk._NatNetClient__create_command_socket()
            if sdk.command_socket is None or sdk.data_socket is None:
                raise RuntimeError("Check Motive interface and NatNet ports")
            self._thread = threading.Thread(target=self._listen, name="rizon-natnet", daemon=True)
            self._thread.start()
            return self
        except (AttributeError, OSError) as exc:
            self.close()
            raise RuntimeError(f"NatNet sockets failed; check the local Motive interface: {exc}") from exc
        except BaseException:
            self.close()
            raise

    def close(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(1.)
        for sock in (self._sdk.command_socket, self._sdk.data_socket):
            if sock:
                sock.close()
        self._publish(None, "NatNet receiver closed")

    def __exit__(self, *_):
        self.close()


class RizonProbeNatNet(RizonNatNet):
    """EE and probe pivots from one NatNet packet. No probe-tip offset is assumed."""

    def __init__(self, name="Rizon4_EE", rigid_body_id=None, probe_name=None, probe_id=None,
                 server_ip="127.0.0.1", client_ip="127.0.0.1", multicast=False):
        if probe_id is not None and (type(probe_id) is not int or probe_id < 0):
            raise ValueError("Expected a nonnegative integer probe streaming ID")
        if probe_name is not None and (not isinstance(probe_name, str) or not probe_name.strip()):
            raise ValueError("Probe name must be nonempty")
        self.probe_name, self.probe_id = probe_name, probe_id
        super().__init__(name, rigid_body_id, server_ip, client_ip, multicast)

    def _targets(self):
        return super()._targets() + [("probe_", self.probe_name, self.probe_id)]


def _passive_candidates(data, ee_points):
    """Reconstructed passive points only. Never use a PointCloud ID as identity."""
    # NatNetTypes.h sMarker.params and SDK SampleClient.cpp. LabeledMarkers
    # includes individually reconstructed *unlabeled* points. Their 32-bit
    # point-cloud ID need not have a zero high word.
    unlabeled = 0x10
    excluded = 0x01 | 0x04 | 0x08 | 0x20  # occluded, model-filled, asset, active LED
    sets = data.marker_set_data
    blocked = [pos for asset in sets.marker_data_list for pos in asset.marker_pos_list]
    flagged = []
    for marker in data.labeled_marker_data.labeled_marker_list:
        if marker.param & unlabeled and not marker.param & excluded:
            flagged.append(marker.pos)
        else:
            blocked.append(marker.pos)
    legacy = sets.unlabeled_markers.marker_pos_list
    # Some Motive streams repeat an observation in both sections. Do not
    # resurrect a point explicitly marked as modeled/occluded in the other.
    points, sources = [], []
    for source, positions in (("unlabeled", legacy), ("unlabeled_flag", flagged)):
        before = len(points)
        for pos in positions:
            if len(pos) != 3 or not all(map(math.isfinite, pos)):
                continue
            # An EE marker can transiently lose its label while the other
            # markers still solve the rigid body. Do not let it become a ball.
            if any(math.dist(pos, other) <= .003 for other in ee_points):
                continue
            if any(math.dist(pos, other) <= .001 for other in blocked):
                continue
            if not any(math.dist(pos, other) <= .0001 for other in points):
                points.append(list(pos))
        if len(points) > before:
            sources.append(source)
    return points, "+".join(sources) or "none"


class RizonBallNatNet(RizonNatNet):
    """Ordered same-packet EE and unassociated passive point observations."""

    def __init__(self, name="Rizon4_EE", rigid_body_id=None, server_ip="127.0.0.1",
                 client_ip="127.0.0.1", multicast=False):
        super().__init__(name, rigid_body_id, server_ip, client_ip, multicast)
        self._rows = deque()
        self._overflow = False
        self._ee_markers = ()

    def _clear_model_rows(self):
        self._rows.clear()

    def _bind(self, bodies):
        super()._bind(bodies)
        if self._bound is not None:
            body = next(b for b in bodies if b.id_num == self._bound[""][1])
            self._ee_markers = tuple(tuple(m.pos) for m in body.rb_marker_list)

    def _frame_extras(self, row, data, captured):
        # Never report transmit or receipt time as a measured mid-exposure.
        exposure = captured if (row["exposure_ticks"] > 0 and captured is not None and
                                -.01 <= row["host_receive_perf_s"]-captured <= .2) else None
        points, source = [], "invalid_ee"
        if row["pose"] is not None:
            ee = RigidTransform(**row["pose"])
            points, source = _passive_candidates(data, [ee.point(p) for p in self._ee_markers])
        row.update(balls=points, ball_source=source, exposure_perf_s=exposure)

    def _record_row(self, row, message):
        if row["pose"] is None:
            row["tracking_issue"] = message
        while self._rows and (len(self._rows) >= 1024 or
                              row["host_receive_perf_s"]-self._rows[0]["host_receive_perf_s"] > 4.):
            self._rows.popleft()
            self._overflow = True
        self._rows.append(row)

    def reset_buffer(self):
        """Discard pre-capture frames only, e.g. after waiting at the START prompt."""
        with self._lock:
            self._rows.clear()
            self._overflow = False

    def drain(self):
        """Consume all unread observations. An overrun invalidates continuity."""
        with self._lock:
            if self._overflow:
                raise ValueError("NatNet frame buffer overflow. Restart capture.")
            rows = list(self._rows)
            self._rows.clear()
            # The only remaining shared reference is the most recent snapshot.
            if rows and rows[-1] is self._row:
                rows[-1] = copy.deepcopy(rows[-1])
        return rows
