"""Synthetic camera packets exercise the physical Quest wire and geometry paths."""
import asyncio
import io
import json
import struct
import time
import unittest
from contextlib import AsyncExitStack
from unittest.mock import Mock, patch

import numpy as np
import cv2
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from holosync.headset_local import HeadsetLocalServer
from holosync.hl2_rgbd import HL2WorldContext
from holosync.quest_depth_overlay import QuestDepthOverlay
from holosync.quest_rgbd import (
    SENSOR_ID, QuestDepthProjection, QuestTelemetry, capture_times, detect_quest, detect_quest_rgb,
    detect_quest_with_preview, _silhouette_center,
)
from tools.run_hl2_color_sort import TelemetryProtocol
from tools.run_quest_color_sort import ConsoleOnly, LiveDepthWindow, QuestCamera


HOST = "127.0.0.1"
IDENTITY = dict(device_id="quest-test", session_id="app", world_id="room")


def packet(number=1, *, empty=False, depth=True, colors=("red",)):
    # 30 mm red cube, 0.36 m to front face, 500 px focal. Off-axis principal
    # point and off-centre colour patch expose vertical and world sign errors.
    w, h, f, cx, cy = 200, 172, 500., 93., 95.
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    rgb = np.full((h, w, 3), 90, "B")
    foreground = np.zeros((h, w), dtype=bool)
    patches = {"red": (112, 63, [230, 15, 22]), "green": (47, 60, [15, 221, 35]),
               "blue": (154, 122, [16, 51, 229])}
    for color in (() if empty else colors):
        x, y, tint = patches[color]
        mask = (abs(xx - x) <= 20) & (abs(yy - y) <= 20)
        foreground |= mask
        rgb[mask] = tint
    jpeg = io.BytesIO()
    Image.fromarray(rgb).save(jpeg, format="JPEG", quality=94)
    jpg = jpeg.getvalue()
    pose = [0., 0., 0., 0., 0., 0., 1.]
    header = struct.pack("<4sHHQq4i4f2i14f4i", b"QCAM", 1, 136, number, 123456,
        w,h,w,h, f,f,cx,h-1-cy, w,h, *pose, *pose, 0,94,len(jpg),int(depth))
    if not depth:
        return header + jpg
    z = np.where(foreground[::-1], .36, .8)
    raw = np.rint((2. - .22 / z) * 65535 / 2.).astype("<u2")
    dpt = bytearray(200)
    struct.pack_into(">4s10i", dpt, 0, b"DPT2", 200,w,h,w,h,3,raw.nbytes,0,7,0)
    projection = np.array([[2*f/w,0,(2*cx+1)/w-1,0],[0,2*f/h,1-(2*cy+1)/h,0],
                           [0,0,1,-.22],[0,0,1,0]])
    struct.pack_into(">16f4f", dpt, 120, *projection.ravel(), -.22,-1.,0.,0.)
    return header + jpg + dpt + raw.tobytes()


def qmeta(n, t):
    return {"cmd":"holosync_camera_frame", "frame_id":n,"local_world_id":"room","device_id":"quest-test",
        "session_id":"app","tracking_valid":True,"sensor_world_revision":1,"capture_device_time_s":t,
        "depth_capture_device_time_s":t,"transmit_device_time_s":t+.001}


def pose(n, t, **changes):
    return {**IDENTITY, "protocol_version":1, "type":"pose", "sequence":n,"pose_frame_id":"unity_center_eye",
        "query_time":t, "local_time":t, "tracking_valid":True, **changes}


class GeometryTest(unittest.TestCase):
    def test_preview_shows_original_rgb_and_measured_z_in_top_down_camera_pixels(self):
        payload = bytearray(packet(number=74, colors=("red", "blue")))
        depth_start = payload.index(b"DPT2") + 200
        raw = np.frombuffer(payload, dtype="<u2", offset=depth_start).reshape(172, 200)
        top_down = raw[::-1]
        # An occluded patch inside the red cube still has a visible RGB surface.
        top_down[55:71, 104:120] = 0
        # This single near texel and adjoining far texels share one decoded RGB pixel.
        top_down[24, 20] = round((2. - .22 / .31) * 65535 / 2.)
        context = HL2WorldContext("quest-test", "room", 1, 1., 3.)
        args = (payload, .03, context, 4., 4.1, 4.004, 4.009)
        reference, expected = detect_quest(*args)
        frame, cubes, projection = detect_quest_with_preview(*args)
        self.assertEqual((frame.sequence, frame.pv_device_time_s, frame.device_time_s),
                         (74, 4.004, 4.009))
        self.assertEqual(cubes, expected)
        np.testing.assert_array_equal(frame.depth, reference.depth)
        image = projection.rgb
        depth = projection.depth_z_rgb
        h, w = depth.shape
        self.assertEqual(image.shape, (h, w, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(depth.dtype, np.float32)

        def at(x, y):
            return int((y + .5) * h / 172), int((x + .5) * w / 200)

        self.assertGreater(int(image[at(112, 63)][0]), 200)
        self.assertTrue(np.isposinf(depth[at(112, 63)]))
        self.assertGreater(int(image[at(154, 122)][2]), 200)
        self.assertAlmostEqual(float(depth[at(154, 122)]), .36, delta=.001)
        self.assertAlmostEqual(float(depth[at(20, 24)]), .31, delta=.001)
        self.assertAlmostEqual(float(depth[at(30, 24)]), .8, delta=.001)

    def test_measured_preview_rejects_rgb_only(self):
        context = HL2WorldContext("quest-test", "room", 1, 1., 3.)
        with self.assertRaisesRegex(ValueError, "without measured depth"):
            detect_quest_with_preview(packet(depth=False), .03, context, 4., 4.1, 4., 4.)

    def test_depth_overlay_preserves_rgb_and_holes_and_inspects_either_view(self):
        overlay = QuestDepthOverlay()
        rgb = np.full((64, 64, 3), 90, dtype=np.uint8)
        rgb[18:32, 34:48] = [231, 25, 15]
        empty = np.full(rgb.shape[:2], np.inf, dtype=np.float32)
        blank = overlay.render(rgb, empty, sequence=4)
        measured = empty.copy()
        measured[25, 41] = .41
        measured[24, 40] = np.nan
        measured[26, 42] = 0.
        before_rgb, before_depth = rgb.copy(), measured.copy()
        rendered = overlay.render(rgb, measured, sequence=4)

        raw_bgr = np.array([15, 25, 231], dtype=np.uint8)
        raw_patch = np.all(blank == raw_bgr, axis=2)
        self.assertGreater(raw_patch.sum(), 0)
        np.testing.assert_array_equal(blank[raw_patch], rendered[raw_patch])
        # The one measured pixel should change just one dot in the overlay on
        # these rows, leaving all neighbouring holes visible.
        ys = np.nonzero(raw_patch)[0]
        changed = np.any(blank != rendered, axis=2)
        changed[:ys.min()] = False
        changed[ys.max() + 1:] = False
        self.assertEqual(changed.sum(), 1)
        dot_y, dot_x = np.argwhere(changed)[0]
        self.assertGreater(dot_x, rendered.shape[1] // 2)
        raw_y, raw_x = np.argwhere(raw_patch).mean(axis=0).astype(int)
        for x, y in ((raw_x, raw_y), (dot_x, dot_y)):
            overlay.on_mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y))
            zoom = overlay.render(rgb, measured, sequence=4)
            self.assertGreater(np.all(zoom == raw_bgr, axis=2).sum(), 4 * raw_patch.sum())
            overlay.on_mouse(cv2.EVENT_RBUTTONDOWN, int(x), int(y))
            np.testing.assert_array_equal(overlay.render(rgb, measured, sequence=4), rendered)
        np.testing.assert_array_equal(rgb, before_rgb)
        np.testing.assert_array_equal(measured, before_depth)

    def test_three_separate_cubes_and_blue_removed(self):
        ctx = HL2WorldContext("quest-test", "room", 1, 1., 3.)
        for detector, has_depth in ((detect_quest, True), (detect_quest_rgb, False)):
            for sequence, colors in enumerate((("red", "green", "blue"), ("red", "green")), 1):
                with self.subTest(detector=detector.__name__, colors=colors):
                    payload = packet(sequence, depth=has_depth, colors=colors)
                    _, cubes = detector(payload, .03, ctx, 4., 4.1, 4., 4.)
                    self.assertCountEqual([cube["color"] for cube in cubes], colors)

    def test_raw_depth_and_rgb_only_fits(self):
        ctx = HL2WorldContext("quest-test","room",1,1.,3.)
        for method, depth, expected in ((detect_quest,True,"quest_rgbd"),
                                         (detect_quest_rgb,False,"quest_rgb_known_size")):
            with self.subTest(method=expected):
                frame, cubes = method(packet(depth=depth),.03,ctx,4.,4.1,4.,4.)
                self.assertEqual(frame.metadata["observation_method"], expected)
                self.assertEqual([c["color"] for c in cubes], ["red"])
                np.testing.assert_allclose(cubes[0]["position"], [.014,.023,-.375], atol=.018)
                _, none = method(packet(empty=True,depth=depth),.03,ctx,4.,4.1,4.,4.)
                self.assertEqual(none, [])

    def test_malformed_depth_never_substituted(self):
        ctx = HL2WorldContext("quest-test","room",1,1.,3.)
        payload = bytearray(packet())
        i = payload.index(b"DPT2")
        struct.pack_into(">i",payload,i+36,0)
        with self.assertRaisesRegex(ValueError, "reprojection"):
            detect_quest(payload,.03,ctx,4.,4.1,4.,4.)
        with self.assertRaisesRegex(ValueError, "claims|claiming"):
            detect_quest_rgb(payload,.03,ctx,4.,4.1,4.,4.)

    def test_rgb_oblique_cube_and_elongated_non_cube(self):
        corners = np.array([[x,y,z] for x in (-.015,.015) for y in (-.015,.015) for z in (-.015,.015)])
        K = np.array([[700.,0.,211.],[0.,660.,162.],[0.,0.,1.]])
        center = np.array([.040,-.022,.39])
        projected, _ = cv2.projectPoints(corners,np.array([.52,.63,.15]),center,K,None)
        contour = cv2.convexHull(projected.astype("f"))
        estimate = _silhouette_center(contour,(320,480),K,.030)
        np.testing.assert_allclose(estimate, center, atol=.002)
        bar = np.array([[10,10],[40,10],[40,85],[10,85]],"f").reshape(-1,1,2)
        self.assertIsNone(_silhouette_center(bar,(320,480),K,.030))

    def test_captures_fenced_by_origin_clock_id_and_depth_stamp(self):
        state = QuestTelemetry(HOST)
        self.assertTrue(state.accept_pose(pose(1,3.),HOST,3.))
        state.fit, state.last_sync = {"scale":1., "offset":0.}, 3.1
        meta = qmeta(7,3.15)
        self.assertEqual(capture_times(meta,7,state,3.2)[1],3.15)
        for patch in ({"frame_id":8}, {"local_world_id":"other"}, {"session_id":"new"},
                      {"tracking_valid":False}, {"capture_device_time_s":2.}, {"depth_capture_device_time_s":0.}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                capture_times({**meta,**patch},7,state,3.2)
        with self.assertRaisesRegex(ValueError,"claims a depth"):
            capture_times(meta,7,state,3.2,rgb_only=True)
        state.accept_pose(pose(2,3.21,world_id="new"),HOST,3.21)
        self.assertIsNone(state.fit)
        self.assertFalse(state.accept_pose(pose(3,3.1),HOST,3.22))


class ReplyQueue(asyncio.DatagramProtocol):
    def __init__(self):
        self.rows = asyncio.Queue()
    def datagram_received(self, data, addr):
        self.rows.put_nowait(json.loads(data))


class LiveWindowTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_fresh_frames_display_and_closing_signals_shutdown(self):
        projection = QuestDepthProjection(np.zeros((32, 32, 3), np.uint8),
                                          np.full((32, 32), .5, np.float32))
        with patch("tools.preview_color_cubes.PreviewWindow") as gui, patch("tools.run_quest_color_sort.time") as clock:
            preview = LiveDepthWindow(.03)
            canvas = gui.return_value
            clock.perf_counter.return_value = 50.

            def pump():
                if canvas.pump.call_count == 1:
                    preview.publish(projection, 10, 47., counts=(3, 0, 0), skew_ms=89.)
                elif canvas.pump.call_count == 2:
                    preview.publish(projection, 11, 49.9, counts=(1, 2, 1), skew_ms=16.)
                elif canvas.pump.call_count == 3:
                    clock.perf_counter.return_value = 53.
                else:
                    return False
                return True

            canvas.pump.side_effect = pump
            closed = asyncio.Event()
            with patch.object(preview.overlay, "render", wraps=preview.overlay.render) as render:
                await asyncio.wait_for(preview.run(closed), 2.)
                render.assert_called_once()
                self.assertEqual(render.call_args.kwargs["sequence"], 11)
            canvas.show.assert_called_once()
            status = " ".join(canvas.show.call_args.args[1].split())
            self.assertIn("R 1 G 2 B 1", status)
            self.assertIn("16 ms", status)
            self.assertEqual(canvas.waiting.call_count, 2)  # Startup, then last shown frame expired.
            self.assertTrue(closed.is_set())
            self.assertFalse(preview.enabled)
            self.assertFalse(preview.wants_frame(55.))


class WireTest(unittest.IsolatedAsyncioTestCase):
    async def test_udp_clock_tcp_camera_to_task_feedback(self):
        recorder = Mock(spec=ConsoleOnly)
        state = QuestTelemetry(HOST)
        service = HeadsetLocalServer(recorder, sensor_id=SENSOR_ID, capture_while_connected=True, camera_ingress="quest_qcam")
        camera = QuestCamera(service,state,recorder,.03)
        loop = asyncio.get_running_loop()
        async with AsyncExitStack() as resources:
            udp, _ = await loop.create_datagram_endpoint(lambda:TelemetryProtocol(state,recorder),local_addr=(HOST,0))
            resources.callback(udp.close)
            tx, replies = await loop.create_datagram_endpoint(ReplyQueue,remote_addr=udp.get_extra_info("sockname"))
            resources.callback(tx.close)
            def send(row):
                tx.sendto(json.dumps(row).encode())
            ws = await resources.enter_async_context(serve(service.handle,HOST,0))
            tcp = await resources.enter_async_context(await asyncio.start_server(camera.receive,HOST,0))
            panel = await resources.enter_async_context(connect(f"ws://{HOST}:{ws.sockets[0].getsockname()[1]}"))
            async def panel_send(kind, **values):
                await panel.send(json.dumps(dict(protocol_version=1,type=kind,request_id=kind,**values)))
            async def until(predicate):
                async with asyncio.timeout(3):
                    while True:
                        row = json.loads(await panel.recv())
                        if predicate(row):
                            return row
            await panel_send("hello",device_id="quest-test")
            await panel_send("color_sort_snapshot")
            initial = await until(lambda row:row["type"]=="color_sort_snapshot")
            self.assertEqual(initial["camera_ingress"], "quest_qcam")
            self.assertEqual(initial["observation_method"], "")
            _, writer = await asyncio.open_connection(HOST,tcp.sockets[0].getsockname()[1])
            resources.callback(writer.close)
            active = asyncio.create_task(camera.process())
            try:
                for i in range(6):
                    t = time.perf_counter()
                    send(pose(i+1,t))
                    request = {**IDENTITY,"protocol_version":1,"type":"sync_request","request_id":str(i),"device_send":t}
                    send(request)
                    reply = await asyncio.wait_for(replies.rows.get(),1.)
                    send({**request,**reply,"type":"sync_result","device_receive":time.perf_counter()})
                    if i != 5: await asyncio.sleep(.45)
                async def camera_send(n, *, depth_status=None, depth_lead_s=0., legacy=False, **changes):
                    image = packet(n,**changes)
                    t = time.perf_counter()
                    if legacy:
                        image = bytearray(image)
                        struct.pack_into("<f", image, 68, .984)
                        for i, sample_time in enumerate((t-.002, t)):
                            send(pose(10+2*n+i, sample_time, position_unity=[0.,0.,0.],
                                      rotation_unity_xyzw=[0.,0.,0.,1.]))
                        async with asyncio.timeout(1):
                            while state.pose["sequence"] != 11+2*n:
                                await asyncio.sleep(.001)
                    else:
                        send(pose(10+2*n,t))
                    meta = qmeta(n,t-(.001 if legacy else .01))
                    if not legacy:
                        meta["camera_pose_space"] = "unity_world"
                    meta["depth_capture_device_time_s"] -= depth_lead_s
                    if depth_status is not None: meta["depth_status"] = depth_status
                    if changes.get("depth") is False: meta["depth_capture_device_time_s"] = 0.
                    cmd = json.dumps(meta).encode()
                    writer.write(struct.pack(">II",len(cmd)+4,2)+cmd+struct.pack(">II",len(image)+4,1)+image)
                    await writer.drain()
                await camera_send(1)
                fresh = await until(lambda row:row["type"]=="color_sort_snapshot" and row["scene_fresh"] and row["tracks"])
                self.assertEqual(fresh["observation_method"],"quest_rgbd")
                self.assertEqual([t["color"] for t in fresh["tracks"]],["red"])
                await panel_send("color_manual_feedback",color_sort_session_id=fresh["color_sort_session_id"],object_id=fresh["tracks"][0]["object_id"],
                                 verdict="fail",confidence=1.,reason="Observed wrong placement")
                await until(lambda row:row["type"]=="color_ack")
                await until(lambda row:row["type"]=="color_sort_snapshot" and row["tracks"][0]["status"]=="fail")
                await asyncio.sleep(.82)  # Allow the board's 750 ms lost-track period to elapse.
                await camera_send(2,empty=True)
                await until(lambda row:row["type"]=="color_sort_snapshot" and row["scene_fresh"] and not row["tracks"])
                async def expect_drop(n, **changes):
                    old_drops = camera.dropped
                    old_stamp = service.color_sort.snapshot()["observed_at_s"]
                    await camera_send(n,**changes)
                    async with asyncio.timeout(2):
                        while camera.dropped == old_drops: await asyncio.sleep(.01)
                    self.assertEqual(service.color_sort.snapshot()["observed_at_s"],old_stamp)
                for n, error in enumerate((cv2.error("degenerate contour"),Image.DecompressionBombError("large JPEG")),3):
                    with patch("tools.run_quest_color_sort.detect_quest", side_effect=error):
                        await expect_drop(n)
                    self.assertFalse(active.done())
                await expect_drop(5,depth=False)
                self.assertEqual(recorder.write.call_args.kwargs["depth_status"], "not_reported")
                await expect_drop(6,depth=False, depth_status="timestamp_missing")
                self.assertIn("depth_status=timestamp_missing", recorder.write.call_args.kwargs["reason"])
                await expect_drop(7,depth=False, depth_status="qualified")
                self.assertEqual(camera.accepted,2)
                preview = Mock()
                preview.enabled = True
                preview.wants_frame.return_value = True
                camera.preview = preview
                camera.allow_rgb = True
                await camera_send(8,depth=False,depth_status="timestamp_missing")
                estimated = await until(lambda row:row.get("observation_method")=="quest_rgb_known_size")
                self.assertEqual([t["color"] for t in estimated["tracks"]],["red"])
                preview.publish.assert_not_called()
                await camera_send(9, colors=("blue",), depth_lead_s=.016)
                await until(lambda row:row.get("observation_method")=="quest_rgbd")
                async with asyncio.timeout(2):
                    while not preview.publish.called:
                        await asyncio.sleep(.01)
                projection, sequence, observed_at = preview.publish.call_args.args
                event = next(event for event in recorder.write.call_args_list
                             if event.args == ("rgbd_pair",) and event.kwargs["sequence"] == 9)
                self.assertEqual((sequence, observed_at), (9, event.kwargs["observed_at_s"]))
                self.assertEqual(preview.publish.call_args.kwargs["counts"], (0, 0, 1))
                self.assertAlmostEqual(preview.publish.call_args.kwargs["skew_ms"], 16., places=3)
                h, w = projection.depth_z_rgb.shape
                blue = int(122.5 * h / 172), int(154.5 * w / 200)
                self.assertGreater(int(projection.rgb[blue][2]), 200)
                self.assertAlmostEqual(float(projection.depth_z_rgb[blue]), .36, delta=.001)
                camera.allow_rgb = False
                await expect_drop(10, depth=False)
                self.assertEqual(preview.publish.call_count, 1)
                camera.rgb_only_mode = True
                await camera_send(11, colors=("green",), depth_lead_s=.35)
                arrow_frame = await until(lambda row: row.get("observation_method") == "quest_rgb_known_size"
                                          and any(t["color"] == "green" for t in row["tracks"]))
                green = next(t for t in arrow_frame["tracks"] if t["color"] == "green")
                self.assertEqual(arrow_frame["world_context"]["frame_id"], "headset_local_world")
                self.assertTrue(green["object_id"])
                self.assertTrue(np.isfinite(green["position"]).all())
                await camera_send(12, colors=("blue",), depth=False, legacy=True)
                async with asyncio.timeout(2):
                    while not any(c.args == ("rgb_size_estimate",) and c.kwargs["sequence"] == 12
                                  for c in recorder.write.call_args_list):
                        await asyncio.sleep(.01)
                samples = [c.kwargs for c in recorder.write.call_args_list
                           if c.args == ("rgb_size_estimate",) and c.kwargs["sequence"] in (11, 12)]
                self.assertEqual([s["depth_device_s"] for s in samples], [None, None])
                self.assertEqual([s["metadata"]["rgb_pose_source"] for s in samples], ["sdk_world", "center_eye+lens"])
                self.assertAlmostEqual(samples[1]["metadata"]["raw_minus_used_y_m"], .984, places=5)
                blue = next(t for t in service.color_sort.snapshot()["tracks"] if t["color"] == "blue")
                self.assertLess(abs(blue["position"][1]), .1)
                self.assertEqual(preview.publish.call_count, 1)
                writer.close()
                await camera.closed.wait()
                self.assertFalse(service.color_sort.snapshot()["scene_fresh"])
            finally:
                active.cancel()
                await asyncio.gather(active,return_exceptions=True)
