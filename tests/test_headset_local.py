import asyncio
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from holosync.color_sort import ColorSortError
from holosync.color_sort_hardware import JsonlRecorder
from holosync.headset_local import FRAME, HeadsetLocalServer, HeadsetTelemetry, context_key
from holosync.hl2_rgbd import HL2WorldContext

HOST = "192.0.2.103"


def pose(sequence=1, device_time=10., world="world-a", ready=True, bound=5., revision=1):
    return {"protocol_version": 1, "type": "pose", "device_id": "hl2-a", "session_id": "app-a",
        "world_id": world, "sequence": sequence, "local_time": device_time - .05,
        "query_time": device_time, "tracking_valid": ready, "sensor_world_ready": ready,
        "sensor_world_id": world if ready else "", "sensor_world_revision": revision,
        "sensor_world_bound_time": bound}


def clock_exchange(state, device_time, index, *, rtt=.020):
    request = {"protocol_version": 1, "type": "sync_request", "device_id": "hl2-a",
        "session_id": "app-a", "world_id": "world-a", "request_id": str(index), "device_send": device_time}
    reply = state.reply(request, HOST, device_time + 100 + rtt / 2, device_time + 100 + rtt / 2 + .001)
    assert reply is not None
    result = {**request, **reply, "protocol_version": 1, "type": "sync_result",
              "device_receive": device_time + rtt + .001}
    state.accept_sync(result, HOST, device_time + 100 + rtt + .002)
    return result


def ready_state():
    state = HeadsetTelemetry(HOST)
    state.accept_pose(pose(), HOST, 110.)
    for i in range(5): clock_exchange(state, 10. + i, i)
    state.accept_pose(pose(2, 14.1), HOST, 114.1)
    return state


class TelemetryAndClockTests(unittest.TestCase):
    def test_pose_after_clock_fit_keeps_current_clock_diagnostic(self):
        state = ready_state()
        self.assertEqual(state.reason, "Sensor context and clock ready")
        state.accept_pose(pose(3, 21.), HOST, 121.)
        self.assertEqual(state.reason, "No recent clock synchronization result")
        with self.assertRaisesRegex(ValueError, "Clock unavailable or expired"):
            state.context(121.)

    def test_no_implicit_world_binding_in_old_app(self):
        state = HeadsetTelemetry(HOST)
        old = pose(); del old["sensor_world_revision"]
        self.assertFalse(state.accept_pose(old, HOST, 110.))
        self.assertIsNone(state.device_id)
        with self.assertRaisesRegex(ValueError, "telemetry"): state.context(110.)

    def test_exact_ip_and_first_valid_device_are_frozen(self):
        state = HeadsetTelemetry(HOST)
        self.assertFalse(state.accept_pose(pose(), "192.0.2.104", 110.))
        self.assertTrue(state.accept_pose(pose(), HOST, 110.))
        other = pose(2, 11.); other["device_id"] = "another-hl2"
        self.assertFalse(state.accept_pose(other, HOST, 111.))
        self.assertEqual(state.device_id, "hl2-a")

    def test_sensor_world_must_match_and_have_positive_binding(self):
        for mutate in (lambda p: p.update(sensor_world_id="wrong"), lambda p: p.update(sensor_world_revision=0),
                       lambda p: p.update(sensor_world_bound_time=0), lambda p: p.update(sensor_world_bound_time=50),
                       lambda p: p.update(tracking_valid=1)):
            state = HeadsetTelemetry(HOST); row = pose(); mutate(row)
            self.assertFalse(state.accept_pose(row, HOST, 110.))

    def test_four_stamp_clock_recovers_offset_not_arrival_time(self):
        state = ready_state()
        self.assertIsNotNone(state.fit)
        self.assertAlmostEqual(state.mapper(114.1)(12.), 112., places=8)
        ctx = state.context(114.1)
        self.assertEqual(context_key(ctx), ("hl2-a", "world-a", 1, 5.))
        self.assertNotAlmostEqual(state.mapper(114.1)(12.), 114.1)

    def test_clock_unavailable_and_expired_do_not_fallback(self):
        state = HeadsetTelemetry(HOST); state.accept_pose(pose(), HOST, 110.)
        with self.assertRaisesRegex(ValueError, "no arrival-time fallback"): state.mapper(110.)
        state = ready_state()
        with self.assertRaisesRegex(ValueError, "expired"): state.mapper(120.)

    def test_replay_wrong_echo_and_high_rtt_rejected(self):
        state = HeadsetTelemetry(HOST); state.accept_pose(pose(), HOST, 110.)
        result = clock_exchange(state, 10., 0)
        self.assertFalse(state.accept_sync(result, HOST, 110.2))
        clock_exchange(state, 11., 1, rtt=.1)
        self.assertEqual(len(state.samples), 1)
        request = dict(result, type="sync_request", request_id="new", device_send=12.)
        reply = state.reply(request, HOST, 112.01, 112.011)
        forged = dict(request, **{k: v for k, v in reply.items() if k not in request})
        forged.update(type="sync_result", device_receive=12.021, host_send=113.)
        self.assertFalse(state.accept_sync(forged, HOST, 112.03))

    def test_loss_of_binding_is_immediate_even_when_bound_time_resets_zero(self):
        state = ready_state()
        self.assertTrue(state.accept_pose(pose(3, 14.2, ready=False, bound=0.), HOST, 114.2))
        with self.assertRaisesRegex(ValueError, "unavailable"): state.context(114.2)

    def test_world_change_clears_clock_and_rejects_late_old_world(self):
        state = ready_state()
        self.assertTrue(state.accept_pose(pose(3, 15., world="world-b", bound=14.8, revision=2), HOST, 115.))
        self.assertIsNone(state.fit); self.assertFalse(state.samples)
        self.assertFalse(state.accept_pose(pose(4, 14.5), HOST, 115.01))
        self.assertEqual(state.pose["world_id"], "world-b")

    def test_stale_received_pose_and_stale_capture_rejected(self):
        state = ready_state()
        with self.assertRaisesRegex(ValueError, "stale"): state.context(115.)
        row = pose(3, 14.2); row["local_time"] = 10.
        self.assertTrue(state.accept_pose(row, HOST, 114.2))
        with self.assertRaisesRegex(ValueError, "capture time"): state.context(114.2)

    def test_clock_residual_and_drift_gate(self):
        state = HeadsetTelemetry(HOST, max_clock_residual=.00001)
        state.accept_pose(pose(), HOST, 110.)
        for i in range(6):
            t = 10. + i
            request = {"protocol_version": 1, "type": "sync_request", "device_id": "hl2-a", "session_id": "app-a",
                       "world_id": "world-a", "request_id": str(i), "device_send": t}
            jitter = (i % 2) * .0005
            reply = state.reply(request, HOST, t + 100.01 + jitter, t + 100.011 + jitter)
            state.accept_sync(dict(request, **{k: v for k, v in reply.items() if k not in request},
                                   device_receive=t+.021, type="sync_result"), HOST, t+100.03)
        self.assertIsNone(state.fit)


class Recorder:
    def __init__(self): self.rows = []
    def write(self, kind, **kwargs): self.rows.append({"event": kind, **kwargs})


def fixture_service():
    now = [114.1]
    service = HeadsetLocalServer(Recorder(), clock=lambda: now[0])
    context = HL2WorldContext("hl2-a", "world-a", 1, 5., 114.1)
    service.bind_context(context)
    frame = SimpleNamespace(device_id="hl2-a", world_id="world-a", world_revision=1,
        observed_at_s=114.0, device_time_s=14., pv_device_time_s=14.01)
    service.submit_frame(context, frame, [{"color": "blue", "position": [.2, .8, -.6], "quality": .9}])
    return service, context, frame, now


class HeadsetPerceptionTests(unittest.TestCase):
    def test_transient_status_reader_keeps_single_event_and_final_snapshot(self):
        replace = Path.replace
        attempts = []
        def publish(src, dest):
            attempts.append(dest)
            if len(attempts) == 1:
                error = PermissionError("monitor has status.json open")
                error.winerror = 5
                raise error
            return replace(src, dest)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            recorder = JsonlRecorder(folder, {})
            try:
                recorder.write("session_started")
                recorder.write("rgbd_pair", observed_at_s=12.)
                recorder.write("backend_snapshot", snapshot={})
                with patch.object(Path, 'replace', publish):
                    recorder.write("session_stopped", final_snapshot={"sequence": 3})
            finally:
                recorder.close()
            self.assertEqual(attempts, [folder / "status.json"] * 2)
            status = json.loads((folder / "status.json").read_text())
            self.assertEqual((status["accepted_cohorts"], status["snapshot"], status["running"]),
                             (1, {"sequence": 3}, False))
            events = [json.loads(line)["event"] for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events, ["session_started", "rgbd_pair", "backend_snapshot", "session_stopped"])

    def test_status_replace_exposes_unrelated_and_persistent_errors(self):
        for winerror, attempts in ((32, 6), (112, 1)):
            with self.subTest(winerror=winerror), tempfile.TemporaryDirectory() as temp:
                recorder = JsonlRecorder(Path(temp) / "run", {})
                failure = OSError("status file error")
                failure.winerror = winerror
                try:
                    with patch.object(Path, "replace", side_effect=failure) as replace, \
                            patch("holosync.color_sort_hardware.time.sleep"), self.assertRaises(OSError) as raised:
                        recorder.write("backend_snapshot", snapshot={})
                finally:
                    recorder.close()
                self.assertIs(raised.exception, failure)
                self.assertEqual(replace.call_count, attempts)

    def test_hl2_pair_and_status_share_frame_acquisition_timebase(self):
        # A capture mapped onto host QPC may be many seconds ahead of the
        # GetTickCount64 epoch on Windows. The log must stay on the QPC axis.
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            ticks = iter((114.05, 114.1, 114.2))
            recorder = JsonlRecorder(folder, {}, clock=lambda: next(ticks))
            try:
                recorder.write("rgbd_pair", observed_at_s=114.01)
                recorder.write("capture_rejected", reason="missing PV image")
                recorder.write("backend_snapshot", snapshot={})
            finally:
                recorder.close()
            rows = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertAlmostEqual(rows[0]["host_monotonic_s"] - rows[0]["observed_at_s"], .04)
            status = json.loads((folder / "status.json").read_text())
            self.assertEqual(status["last_capture_monotonic_s"], 114.01)
            self.assertEqual(status["updated_at_monotonic_s"], rows[-1]["host_monotonic_s"])
            self.assertEqual((status["accepted_cohorts"], status["rejected_cohorts"]), (1, 1))

    def test_y_up_positions_are_not_relabelled_ots_or_workcell(self):
        service, _, _, _ = fixture_service(); snapshot = service.color_sort.snapshot()
        self.assertEqual(snapshot["frame_id"], FRAME)
        self.assertEqual(snapshot["tracks"][0]["position"], [.2, .8, -.6])
        self.assertEqual(snapshot["world_context"]["coordinate_convention"], "right_handed_y_up")
        self.assertFalse(snapshot["placement_configured"]); self.assertFalse(snapshot["complete"])
        self.assertEqual(snapshot["task_mode"], "perception_only")
        self.assertEqual(snapshot["progress"], {"red": 0, "green": 0, "blue": 0})

    def test_temporary_context_loss_hides_and_rejects_actions(self):
        service, _, _, _ = fixture_service(); service.set_available(False)
        snapshot = service.color_sort.snapshot()
        self.assertFalse(snapshot["scene_fresh"]); self.assertEqual(snapshot["tracks"], [])
        with self.assertRaisesRegex(ColorSortError, "Fresh"):
            service.authorize_color_command("hl2-a", {"type": "color_operation_start", "color_sort_session_id": service.color_sort.session_id})

    def test_world_change_creates_new_backend_session_and_clears_state(self):
        service, _, _, _ = fixture_service()
        service.color_sort.start_operation("hl2-a", "blue")
        previous = service.color_sort.session_id
        new = HL2WorldContext("hl2-a", "world-b", 2, 14.2, 114.3)
        self.assertTrue(service.bind_context(new))
        snapshot = service.color_sort.snapshot()
        self.assertNotEqual(previous, snapshot["color_sort_session_id"])
        self.assertEqual(snapshot["tracks"], []); self.assertEqual(snapshot["operations"], [])
        self.assertFalse(service.bind_context(new))

    def test_frame_world_age_and_binding_fences(self):
        for attribute, value in (("world_id", "old-world"), ("world_revision", 0), ("observed_at_s", 110.),
                                  ("device_time_s", 2.), ("pv_device_time_s", 2.)):
            service, context, frame, _ = fixture_service(); setattr(frame, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError): service.submit_frame(context, frame, [])

    def test_manual_fail_exact_id_and_no_fabricated_success(self):
        service, _, _, _ = fixture_service(); track = service.color_sort.snapshot()["tracks"][0]
        service.color_sort.manual_feedback("hl2-a", track["object_id"], "fail", 1, "test")
        updated = service.color_sort.snapshot()
        self.assertEqual(updated["tracks"][0]["status"], "fail"); self.assertFalse(updated["complete"])

    def test_network_observation_and_observer_writes_rejected(self):
        service, _, _, _ = fixture_service()
        with self.assertRaisesRegex(ColorSortError, "local HL2"):
            service.authorize_color_command("hl2-a", {"type": "color_observations"})
        with self.assertRaisesRegex(ColorSortError, "read-only"):
            service.authorize_color_command("robot-shadow", {"type": "color_manual_feedback"})
        with self.assertRaisesRegex(ColorSortError, "session"):
            service.authorize_color_command("hl2-a", {"type": "color_manual_feedback", "color_sort_session_id": "old"})

    def test_cli_help_does_not_open_hardware(self):
        result = subprocess.run([sys.executable, "tools/run_hl2_color_sort.py", "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--hl2-host", result.stdout)


class HeadsetWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_commit_rechecks_world_tracking_and_clock_after_lock_wait(self):
        from tools.run_hl2_color_sort import publish_frame
        for change in ("world", "tracking", "clock"):
            with self.subTest(change=change):
                service, original, frame, _ = fixture_service()
                class State:
                    fit = {"scale": 1., "offset": 100.}
                    current = original
                    failure = None
                    def context(self, now):
                        if self.failure: raise ValueError(self.failure)
                        return self.current
                state = State()
                frame.sequence, frame.received_at_s, frame.metadata = 1, 114.05, {}
                await service.lock.acquire()
                pending = asyncio.create_task(publish_frame(service, state, context_key(original), frame,
                    [{"color": "blue", "position": [8., 8., 8.], "quality": .9}], service.recorder))
                await asyncio.sleep(0)  # Publication is now suspended on the actual service lock.
                self.assertFalse(pending.done())
                if change == "world":
                    state.current = HL2WorldContext("hl2-a", "new-world", 2, 14.1, 114.1)
                    service.bind_context(state.current)  # The heartbeat already advanced the world.
                else:
                    state.failure = "Headset tracking unavailable" if change == "tracking" else "Clock expired"
                    service.set_available(False)
                expected_session = service.color_sort.session_id
                expected_records = len(service.recorder.rows)
                service.lock.release()
                with self.assertRaises(ValueError): await pending
                self.assertEqual(service.color_sort.session_id, expected_session)
                self.assertEqual(len(service.recorder.rows), expected_records)
                self.assertFalse(service.color_sort.snapshot()["scene_fresh"])
                self.assertEqual(service.color_sort.snapshot()["tracks"], [])
                if change == "world": self.assertEqual(service.color_sort.context.world_id, "new-world")

    async def test_snapshot_and_manual_fail_use_actual_existing_transport(self):
        service, _, _, _ = fixture_service()
        async with serve(service.handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"protocol_version": 1, "type": "hello", "device_id": "hl2-a"})); await ws.recv()
                await ws.send(json.dumps({"protocol_version": 1, "type": "color_sort_snapshot", "request_id": "s"}))
                snapshot = json.loads(await ws.recv())
                self.assertEqual(snapshot["task_mode"], "perception_only")
                track = snapshot["tracks"][0]
                await ws.send(json.dumps({"protocol_version": 1, "type": "color_manual_feedback", "request_id": "f",
                    "color_sort_session_id": snapshot["color_sort_session_id"], "object_id": track["object_id"],
                    "verdict": "fail", "confidence": 1, "reason": "software fixture"}))
                self.assertEqual(json.loads(await ws.recv())["type"], "color_ack")
                fresh = json.loads(await ws.recv())
                self.assertEqual(fresh["tracks"][0]["status"], "fail")
                self.assertFalse(fresh["complete"])
