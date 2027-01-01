"""Single HL2 RGB-D -> perception-only HoloSync backend. No OTS or robot motion."""
import argparse
import asyncio
from contextlib import suppress
from datetime import datetime
import ipaddress
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from websockets.asyncio.server import serve
from holosync.color_sort_hardware import JsonlRecorder
from holosync.headset_local import HeadsetLocalServer, HeadsetTelemetry, context_key
from holosync.hl2_rgbd import HL2RGBDReader, HL2StreamError, HL2TimingRejected, detect_frame

RECONNECT_DELAYS = (1., 2., 4., 8.)


class TaskConnectionEnded(Exception):
    """The task connection that opened these streams no longer owns them."""


class TelemetryProtocol(asyncio.DatagramProtocol):
    def __init__(self, state, recorder): self.state, self.recorder, self.transport = state, recorder, None
    def connection_made(self, transport): self.transport = transport
    def datagram_received(self, data, address):
        received = time.perf_counter()
        try:
            message = json.loads(data.decode("utf-8"))
            if not isinstance(message, dict): return
            if message.get("type") == "sync_request":
                reply = self.state.reply(message, address[0], received, time.perf_counter())
                if reply: self.transport.sendto(json.dumps(reply, allow_nan=False).encode(), address)
                return
            accept = self.state.accept_pose if message.get("type") == "pose" else self.state.accept_sync
            if accept(message, address[0], received):
                self.recorder.write("headset_telemetry", message=message, received_at_s=received,
                                    clock_fit=self.state.fit, source_ip=address[0])
        except (UnicodeDecodeError, ValueError, TypeError, KeyError): return


async def publish_frame(service, state, expected_key, frame, detections, recorder, required_connection=None):
    """Revalidate after acquiring the lock; waiting is a context-changing await."""
    async with service.lock:
        if required_connection is not None and service.get_device_connection(expected_key[0]) is not required_connection:
            raise TaskConnectionEnded()
        # UDP callbacks and heartbeat can run while this task waits for the
        # transport lock. Never bind an earlier pre-lock world snapshot back.
        latest = state.context(time.perf_counter())
        if expected_key != context_key(latest):
            raise ValueError("World changed before committing RGB-D detections")
        service.bind_context(latest)
        service.submit_frame(latest, frame, detections)
        recorder.write("rgbd_pair", sequence=frame.sequence, observed_at_s=frame.observed_at_s,
                       received_at_s=frame.received_at_s, device_time_s=frame.device_time_s,
                       pv_device_time_s=frame.pv_device_time_s, metadata=frame.metadata,
                       clock_fit=state.fit)
        await service.broadcast_color_sort()


async def receiver_call(operation, *args):
    # Interrupting to_thread doesn't interrupt the actual SDK operation. Drain
    # the in-flight open/read before finally closes those same stream sockets.
    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            await task
        raise


async def capture_rgbd(args, recorder, state, service, started):
    reader = None
    reader_key = None
    reader_connection = None
    opened_at = None
    gated = getattr(args, "capture_while_connected", False)
    last_notice = None
    failures = 0
    last_progress = started
    accepted = rejected = pairs_with_detections = 0
    last_report = None
    last_accepted = None
    last_counts = {}
    last_drop = None

    def report(*, force=False):
        nonlocal last_report, last_drop
        now = time.perf_counter()
        if not (accepted or rejected):
            return
        if not force and last_report is not None and now - last_report < 5:
            return
        last_report = now
        detail = "waiting for first accepted pair"
        if last_accepted is not None:
            colors = " ".join(f"{color}={last_counts[color]}" for color in ("red", "green", "blue"))
            detail = f"last accepted capture {now - last_accepted:.2f} s ago ({colors})"
        print(f"RGB-D pairs | accepted={accepted} dropped={rejected} | with cubes={pairs_with_detections}/{accepted} | {detail}"
              + (f" | latest drop this interval: {last_drop}" if last_drop else ""), flush=True)
        last_drop = None

    def notice(message):
        nonlocal last_notice
        if last_notice != message:
            print(message, flush=True)
            last_notice = message

    async def release():
        nonlocal reader, reader_key, reader_connection
        if reader is not None:
            try:
                await receiver_call(reader.close)
            except Exception as error:
                recorder.write("sensor_close_error", reason=str(error))
            finally:
                reader, reader_key, reader_connection = None, None, None

    try:
        while args.duration is None or time.perf_counter() - started < args.duration:
            connection = None
            if gated:
                connection = service.get_device_connection(state.device_id)
                if reader is not None and connection is not reader_connection:
                    recorder.write("sensor_capture_paused", device_id=state.device_id,
                                   reason="owning task connection ended")
                    service.set_available(False)
                    await release()
                    failures = 0
                    last_accepted = None
                    continue
                if connection is None:
                    notice("RGB-D capture paused. Waiting for the sensor headset to connect to the task panel.")
                    await asyncio.sleep(.1)
                    continue
            try:
                now = time.perf_counter()
                context = state.context(now)
                mapping = state.mapper(now)
            except ValueError as error:
                notice(str(error) + " | " + state.reason)
                await asyncio.sleep(.1)
                continue
            key = context_key(context)
            try:
                if reader_key != key:
                    last_accepted = None
                    await release()
                    if gated and service.get_device_connection(context.device_id) is not connection:
                        continue
                    notice(f"Clock and tracking ready for {context.device_id}. Opening Long Throw and PV on {args.hl2_host}.")
                    recorder.write("sensor_open_requested", device_id=context.device_id, world_id=context.world_id,
                                   sensor_world_revision=context.revision, clock_fit=state.fit)
                    reader = HL2RGBDReader(args.hl2_host, args.sdk_path, args.output / "hl2_calibration")
                    reader_connection = connection
                    opened_at = time.perf_counter()
                    await receiver_call(reader.open, context.device_id)
                    reader_key = key
                    last_progress = time.perf_counter()
                    recorder.write("sensor_stream_opened", device_id=context.device_id, world_id=context.world_id,
                                   sensor_world_revision=context.revision, pv_confirmation=reader.pv_confirmation)
                    notice(f"PV ready ({reader.pv_confirmation}). Receivers opened; waiting for first accepted RGB-D pair.")
                    # Opening can take longer than the telemetry freshness limit.
                    # Take fresh context and clock stamps before the first read.
                    continue
                frame = await receiver_call(reader.read, context, mapping)
                if frame is None:
                    if time.perf_counter() - last_progress > 8.:
                        port = 3810 if reader.waiting_for.startswith("PV") else 3805
                        raise HL2StreamError("RGB-D frame wait", args.hl2_host, port, reader.waiting_for)
                    report()
                    await asyncio.sleep(.01)
                    continue
                last_progress = time.perf_counter()
                if gated and frame.observed_at_s < opened_at:
                    continue
                if key != context_key(state.context(last_progress)):
                    raise ValueError("World changed while reading RGB-D")
                detections = await asyncio.to_thread(detect_frame, frame, args.cube_size_mm / 1000,
                                                     allow_upright_columns=False)
                await publish_frame(service, state, key, frame, detections, recorder, connection)
                failures = 0
                accepted += 1
                if detections:
                    pairs_with_detections += 1
                last_accepted = frame.observed_at_s
                last_counts = {color: sum(d["color"] == color for d in detections)
                               for color in ("red", "green", "blue")}
                notice("Receiving anonymous RGB-D detections")
                report(force=accepted == 1)
            except TaskConnectionEnded:
                continue
            except HL2StreamError as error:
                # Keep WebSocket and UDP running so the operator can recover
                # camera access or tracking without restarting the entire test.
                service.set_available(False)
                delay = RECONNECT_DELAYS[min(failures, len(RECONNECT_DELAYS) - 1)]
                failures += 1
                recorder.write("sensor_stream_error", stage=error.stage, host=error.host,
                               port=error.port, reason=error.detail, retry_after_s=delay)
                notice(f"{error}. Retrying sensors in {delay:g} s; task and telemetry connections remain open.")
                await release()
                if args.duration is not None:
                    delay = max(0., min(delay, started + args.duration - time.perf_counter()))
                await asyncio.sleep(delay)
            except ValueError as error:
                last_progress = time.perf_counter()
                rejected += 1
                last_drop = str(error)
                recorder.write("capture_rejected", reason=last_drop)
                if isinstance(error, HL2TimingRejected):
                    # Dropping one sample must not change the capture time of
                    # the last accepted one. Its existing scene TTL still runs.
                    try:
                        same_world = context_key(state.context(last_progress)) == key
                    except ValueError:
                        same_world = False
                    if not same_world:
                        service.set_available(False)
                else:
                    service.set_available(False)
                report()
                await asyncio.sleep(.01)
    finally:
        try:
            await release()
        finally:
            report(force=True)


async def run(args):
    config = {"mode": "headset_local", "task_mode": "perception_only", "hl2_host": args.hl2_host,
              "device_id": args.device_id, "cube_size_m": args.cube_size_mm / 1000,
              "capture_while_connected": args.capture_while_connected,
              "robot_mode": "observer_only", "no_arrival_time_fallback": True}
    recorder = JsonlRecorder(args.output, config, clock=time.perf_counter)
    state = HeadsetTelemetry(args.hl2_host, args.device_id)
    service = HeadsetLocalServer(recorder, cube_size=config["cube_size_m"],
                                 capture_while_connected=args.capture_while_connected)
    loop = asyncio.get_running_loop()
    udp = None
    started = time.perf_counter()
    stop = asyncio.Event()

    async def heartbeat():
        while not stop.is_set():
            async with service.lock:
                try:
                    context = state.context(time.perf_counter())
                    service.bind_context(context)
                except ValueError:
                    service.set_available(False)
                service.color_sort.poll()
                await service.broadcast_color_sort()
            await asyncio.sleep(.1)

    try:
        udp, _ = await loop.create_datagram_endpoint(lambda: TelemetryProtocol(state, recorder),
                                                     local_addr=(args.bind, args.telemetry_port))
        async with serve(service.handle, args.bind, args.port, max_size=65536, max_queue=16,
                         ping_interval=10, ping_timeout=10, close_timeout=2):
            print(f"Single-HL2 perception test: ws://{args.bind}:{args.port}", flush=True)
            print(f"HL2 sensor source: {args.hl2_host}; telemetry UDP {args.telemetry_port}", flush=True)
            print(f"Recording: {args.output.resolve()}", flush=True)
            if args.capture_while_connected:
                print("Headset Disconnect pauses RGB-D capture. Connect to resume. Ctrl+C stops this test.", flush=True)
            else:
                print("Headset Disconnect leaves sensor capture running. Press Ctrl+C here to stop the test.", flush=True)
            print("No target geometry: no automatic placement success. Do not also run capture_ots.py on this UDP port.", flush=True)
            recorder.write("session_started")
            watcher = asyncio.create_task(heartbeat())
            try:
                await capture_rgbd(args, recorder, state, service, started)
            finally:
                stop.set(); watcher.cancel()
                with suppress(asyncio.CancelledError): await watcher
    finally:
        if udp is not None: udp.close()
        service.set_available(False)
        try:
            recorder.write("session_stopped", final_snapshot=service.color_sort.snapshot())
        finally:
            recorder.close()
        print("Single-HL2 session stopped. Recording closed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hl2-host", required=True, help="Exact HL2 IP; only its telemetry is accepted")
    parser.add_argument("--bind", required=True, help="This PC's LAN IP for both WebSocket and UDP")
    parser.add_argument("--device-id", help="Optional exact ID; otherwise freeze the first valid device from --hl2-host")
    parser.add_argument("--cube-size-mm", type=float, default=30.)
    parser.add_argument("--capture-while-connected", action="store_true",
                        help="Read RGB-D only while the sensor headset is connected to the color-task service")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--telemetry-port", type=int, default=42123)
    parser.add_argument("--sdk-path", type=Path, default=Path("external/hl2ss/viewer"))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/hl2_local" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    try:
        ipaddress.ip_address(args.hl2_host); ipaddress.ip_address(args.bind)
        if args.device_id is not None and (not args.device_id.strip() or len(args.device_id) > 64): raise ValueError("device-id must be an exact nonempty device identifier")
        if not 10 <= args.cube_size_mm <= 150: raise ValueError("cube-size-mm must be the measured 10..150 mm size")
        if args.duration is not None and not 0 < args.duration < float("inf"): raise ValueError("duration must be finite and positive")
        if not 1 <= args.port <= 65535 or not 1 <= args.telemetry_port <= 65535: raise ValueError("invalid port")
        asyncio.run(run(args))
    except ImportError as error:
        parser.exit(2, f"HL2 SDK dependency missing: {error}. Install SDK dependencies into this repository's .venv (including av and requests).\n")
    except (ValueError, OSError, RuntimeError) as error: parser.exit(2, f"HL2 workflow stopped: {error}\n")


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
