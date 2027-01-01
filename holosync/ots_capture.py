"""Motive NatNet and Unity pose capture for offline OTS registration."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from queue import Empty, Queue
from datetime import datetime, timezone
from pathlib import Path


def _json_line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def resolve_motive_clock_local(server_ip, client_ip, override=None):
    """Choose local QPC only for same-address setups unless explicitly overridden."""
    return server_ip == client_ip if override is None else bool(override)


class CaptureFiles:
    def __init__(self, root, metadata):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise ValueError("capture output directory must be empty; do not append unrelated runs")
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "devices").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.paths = {}
        self.counts = {"motive_frames": 0, "device_poses": 0, "clock_samples": 0}
        self.metadata = dict(metadata)
        self.metadata.update({"capture_started_utc": datetime.now(timezone.utc).isoformat(),
                              "host_clock": "time.perf_counter seconds"})
        (self.root / "session.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        self.motive = (self.root / "motive.jsonl").open("a", encoding="utf-8", buffering=1)

    def write_motive(self, row):
        with self.lock:
            self.motive.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            self.counts["motive_frames"] += 1

    def write_device(self, row):
        device_id = str(row.get("device_id", "unknown"))
        key = hashlib.sha256(device_id.encode("utf-8")).hexdigest()[:12]
        with self.lock:
            if device_id not in self.paths:
                name = f"{key}.jsonl"
                self.paths[device_id] = name
                (self.root / "devices" / "index.json").write_text(
                    json.dumps(self.paths, indent=2, ensure_ascii=False), encoding="utf-8")
            path = self.root / "devices" / self.paths[device_id]
            with path.open("a", encoding="utf-8", buffering=1) as stream:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if row.get("type") == "pose":
                self.counts["device_poses"] += 1
            elif row.get("type") == "sync_result":
                self.counts["clock_samples"] += 1

    def close(self):
        with self.lock:
            self.motive.close()
            self.metadata["capture_finished_utc"] = datetime.now(timezone.utc).isoformat()
            self.metadata["counts"] = dict(self.counts)
            (self.root / "session.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")


class QpcBridge:
    """Map Motive's Windows high-resolution host ticks to this process clock."""
    def __init__(self, tick_frequency=None, enabled=True):
        self.frequency = float(tick_frequency) if tick_frequency else None
        self.offset = None
        if not enabled:
            return
        if os.name != "nt":
            return
        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            qpf = ctypes.c_longlong()
            qpc = ctypes.c_longlong()
            if not kernel.QueryPerformanceFrequency(ctypes.byref(qpf)):
                return
            if self.frequency is None:
                self.frequency = float(qpf.value)
            kernel.QueryPerformanceCounter(ctypes.byref(qpc))
            before = qpc.value
            perf = time.perf_counter()
            kernel.QueryPerformanceCounter(ctypes.byref(qpc))
            self.offset = perf - ((before + qpc.value) * .5 / self.frequency)
        except Exception:
            self.frequency = None
            self.offset = None

    def to_host_time(self, ticks):
        if not self.frequency or self.offset is None or not ticks:
            return None
        return float(ticks) / self.frequency + self.offset


class DeviceUdpReceiver(threading.Thread):
    def __init__(self, files, bind_host="0.0.0.0", bind_port=42123):
        super().__init__(name="holosync-device-capture", daemon=True)
        self.files = files
        self.bind_host, self.bind_port = bind_host, bind_port
        self.stop_event = threading.Event()
        self.socket = None
        self.error = None

    def run(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((self.bind_host, self.bind_port))
            sock.settimeout(.25)
            self.socket = sock
        except OSError as exc:
            self.error = exc
            return
        while not self.stop_event.is_set():
            try:
                data, address = self.socket.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            host_receive = time.perf_counter()
            try:
                message = json.loads(data.decode("utf-8"))
                if not isinstance(message, dict):
                    raise ValueError("telemetry must be a JSON object")
                if message.get("type") == "sync_request":
                    reply = {"type": "sync_reply", "request_id": message.get("request_id"),
                             "device_send": message.get("device_send"), "host_receive": host_receive}
                    reply["host_send"] = time.perf_counter()
                    self.socket.sendto(_json_line(reply), address)
                elif message.get("type") in ("pose", "sync_result"):
                    message["host_receive_time"] = host_receive
                    message["source_address"] = address[0]
                    self.files.write_device(message)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                print(f"Ignoring invalid device telemetry packet from {address[0]}: {exc}")
        try:
            self.socket.close()
        except OSError:
            pass

    def stop(self):
        self.stop_event.set()
        if self.socket:
            try:
                self.socket.close()
            except OSError:
                pass


def capture_natnet(args, files, stop_event):
    if not args.motive_clock_local:
        return capture_natnet_with_sdk_clock(args, files, stop_event)

    vendor = Path(__file__).resolve().parents[1] / "vendor" / "NatNetSDK" / "PythonClient"
    sys.path.insert(0, str(vendor))
    from NatNetClient import NatNetClient

    bridge = QpcBridge(args.motive_tick_frequency, enabled=args.motive_clock_local)
    files.metadata.update({"motive_server_ip": args.server_ip, "natnet_client_ip": args.client_ip,
                          "natnet_multicast": not args.unicast,
                          "motive_unit_scale_to_m": args.motive_unit_scale,
                          "motive_axis_map": args.motive_axis_map,
                          "motive_tick_frequency": bridge.frequency,
                          "motive_clock_local": args.motive_clock_local,
                          "motive_clock_sync_method": "same-host QPC/perf_counter"})
    client = NatNetClient()
    client.set_client_address(args.client_ip)
    client.set_server_address(args.server_ip)
    client.set_use_multicast(not args.unicast)
    client.set_print_level(0)
    bodies = {}
    frames = {"received": 0}
    callback_lock = threading.Lock()

    def body_listener(body_id, position, rotation, tracking_valid, marker_error):
        with callback_lock:
            bodies[str(body_id)] = {"position_raw": list(position), "rotation_xyzw": list(rotation),
                                    "tracking_valid": tracking_valid, "marker_error": marker_error}

    def frame_listener(frame):
        receipt = time.perf_counter()
        with callback_lock:
            body_snapshot = dict(bodies)
            bodies.clear()
        camera_tick = int(frame.get("camera_mid_exposure_timestamp", 0) or 0)
        transmit_tick = int(frame.get("transmit_timestamp", 0) or 0)
        receive_tick = int(frame.get("camera_data_received_timestamp", 0) or 0)
        if camera_tick:
            sample_tick, source = camera_tick, "camera_mid_exposure"
        elif transmit_tick:
            sample_tick, source = transmit_tick, "transmit"
        else:
            sample_tick, source = 0, "client_receive"
        capture_time = bridge.to_host_time(sample_tick) if sample_tick else None
        if capture_time is None:
            capture_time, source = receipt, "client_receive"
        row = {"type": "motive_frame", "frame_number": int(frame.get("frame_number", -1)),
               "host_receive_time": receipt, "capture_host_time": capture_time,
               "capture_time_source": source, "natnet_timestamp": frame.get("timestamp"),
               "camera_mid_exposure_ticks": camera_tick, "camera_data_received_ticks": receive_tick,
               "transmit_ticks": transmit_tick, "motive_timecode": frame.get("timecode"),
               "motive_timecode_subframe": frame.get("timecode_sub"), "rigid_bodies": body_snapshot}
        files.write_motive(row)
        frames["received"] += 1

    client.rigid_body_data_listener = body_listener
    client.new_frame_listener = frame_listener
    if not client.run():
        raise RuntimeError("NatNet client could not start; check server/client IPs and streaming settings")
    print("NatNet listener started; waiting for Motive frames. Use Ctrl+C to stop.")
    deadline = time.monotonic() + 5
    while not stop_event.is_set() and time.monotonic() < deadline and not client.connected():
        time.sleep(.1)
    if not client.connected():
        client.shutdown()
        raise RuntimeError("NatNet did not connect. Verify Motive Data Streaming, IPs, ports and multicast mode.")
    print(f"NatNet connected: server={client.server_ip_address}, client={client.local_ip_address}, "
          f"version={client.get_nat_net_version_server()}")
    try:
        while not stop_event.is_set():
            time.sleep(.25)
            if args.seconds and time.monotonic() - args.start_monotonic >= args.seconds:
                stop_event.set()
    finally:
        client.shutdown()
    return frames["received"]


def _natnet_bridge_frame_to_row(event):
    """Convert a native NatNet SDK bridge event to the capture JSONL schema."""
    capture_time = event.get("capture_host_time")
    if isinstance(capture_time, bool) or not isinstance(capture_time, (int, float)) or not math.isfinite(capture_time):
        capture_time = None
    timestamp_age = event.get("motive_timestamp_age_seconds")
    if isinstance(timestamp_age, bool) or not isinstance(timestamp_age, (int, float)) or not math.isfinite(timestamp_age) or timestamp_age < 0:
        timestamp_age = None
    return {
        "type": "motive_frame",
        "frame_number": int(event.get("frame_number", -1)),
        "host_receive_time": float(event["host_receive_time"]),
        "capture_host_time": capture_time,
        "capture_time_source": str(event.get("capture_time_source", "clock_sync_unavailable")),
        "natnet_timestamp": event.get("natnet_timestamp"),
        "camera_mid_exposure_ticks": int(event.get("camera_mid_exposure_ticks", 0) or 0),
        "camera_data_received_ticks": int(event.get("camera_data_received_ticks", 0) or 0),
        "transmit_ticks": int(event.get("transmit_ticks", 0) or 0),
        "motive_timestamp_age_seconds": timestamp_age,
        "motive_tick_frequency": event.get("motive_tick_frequency"),
        "motive_timecode": event.get("motive_timecode"),
        "motive_timecode_subframe": event.get("motive_timecode_subframe"),
        "rigid_bodies": event.get("rigid_bodies", {}),
    }


def capture_natnet_with_sdk_clock(args, files, stop_event):
    """Receive remote Motive frames through NatNet SDK clock synchronization."""
    bridge = Path(args.natnet_clock_bridge) if args.natnet_clock_bridge else (
        Path(__file__).resolve().parents[1] / "tools" / "natnet_clock_bridge.exe")
    if not bridge.is_file():
        raise RuntimeError(f"NatNet clock bridge not found at {bridge}; build it with "
                           ".\\tools\\build_natnet_clock_bridge.ps1")

    connection = "unicast" if args.unicast else "multicast"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    process = subprocess.Popen(
        [str(bridge), args.server_ip, args.client_ip, connection],
        stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", errors="replace",
        bufsize=1, creationflags=creationflags)
    events = Queue()

    def read_events():
        try:
            for line in process.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.put(json.loads(line))
                except json.JSONDecodeError:
                    print(f"Ignoring invalid NatNet clock bridge line: {line[:200]}")
        finally:
            events.put(None)

    threading.Thread(target=read_events, name="natnet-clock-bridge-reader", daemon=True).start()
    started = time.monotonic()
    connected = False
    frames_received = 0
    try:
        while not stop_event.is_set():
            if args.seconds and time.monotonic() - args.start_monotonic >= args.seconds:
                stop_event.set()
                break
            if not connected and time.monotonic() - started > 15:
                raise RuntimeError("NatNet SDK clock bridge did not connect within 15 seconds; check Motive streaming, "
                                   "IPs, NatNet ports and multicast/unicast mode.")
            try:
                event = events.get(timeout=.2)
            except Empty:
                if process.poll() is not None:
                    raise RuntimeError(f"NatNet SDK clock bridge exited with code {process.returncode}")
                continue
            if event is None:
                if not stop_event.is_set():
                    raise RuntimeError(f"NatNet SDK clock bridge ended unexpectedly (exit code {process.poll()})")
                break
            if event.get("type") == "status" and event.get("status") == "connected":
                connected = True
                files.metadata.update({
                    "motive_server_ip": args.server_ip,
                    "natnet_client_ip": args.client_ip,
                    "natnet_multicast": not args.unicast,
                    "motive_unit_scale_to_m": args.motive_unit_scale,
                    "motive_tick_frequency": event.get("motive_tick_frequency"),
                    "motive_clock_local": False,
                    "motive_clock_sync_method": event.get("clock_sync_method"),
                    "natnet_sdk_version": event.get("natnet_sdk_version"),
                    "natnet_version": event.get("natnet_version"),
                    "motive_server_version": event.get("server_version"),
                    "motive_server_app": event.get("server_app"),
                    "local_qpc_frequency": event.get("local_qpc_frequency"),
                })
                print("NatNet SDK connected: "
                      f"server={args.server_ip}, app={event.get('server_app')}, "
                      f"NatNet={event.get('natnet_version')}, "
                      f"clock sync={event.get('clock_sync_method')}")
            elif event.get("type") == "frame":
                files.write_motive(_natnet_bridge_frame_to_row(event))
                frames_received += 1
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        if process.stdout:
            process.stdout.close()
    if not connected and not stop_event.is_set():
        raise RuntimeError("NatNet SDK clock bridge stopped before connecting")
    print(f"Received {frames_received} NatNet SDK frames with remote-clock timing")
    return frames_received
