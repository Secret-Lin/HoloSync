import unittest
import json

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from holosync.color_sort import ColorSortBoard, ColorSortError
from holosync.server import CollaborationServer


class ColorSortBoardTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.board = ColorSortBoard(
            clock=lambda: self.now,
            targets={"blue": {"center": [0.0, 0.0], "surface_z_m": 0.0,
                              "xy_tolerance_m": 0.04}},
            cube_size=0.04, success_hold_s=0.4, lost_timeout_s=0.5,
            fusion_window_s=0.15)

    def observe(self, sensor, detections, frame="ots_world"):
        return self.board.submit_observations("camera-user", {
            "sensor_id": sensor, "frame_id": frame, "observed_at_s": self.now,
            "detections": detections})

    @staticmethod
    def cube(color="blue", position=(0.0, 0.0, 0.02), quality=0.9):
        return {"color": color, "position": list(position), "quality": quality}

    def test_frontend_has_no_id_backend_fuses_cameras_and_assigns_ephemeral_id(self):
        first = self.observe("cam-a", [self.cube(position=(0.0, 0.0, 0.02))])
        track_id = first["tracks"][0]["object_id"]
        second = self.observe("cam-b", [self.cube(position=(0.01, 0.0, 0.02))])
        self.assertEqual(len(second["tracks"]), 1)
        self.assertEqual(second["tracks"][0]["object_id"], track_id)
        self.assertEqual(second["tracks"][0]["sensors"], ["cam-a", "cam-b"])
        self.assertAlmostEqual(second["tracks"][0]["position"][0], .005)
        self.assertEqual(second["tracks"][0]["position_estimator"]["new_capture_count"], 1)

    def test_distinct_detections_from_same_camera_do_not_merge(self):
        snapshot = self.observe("cam-a", [self.cube(position=(0.5, 0.0, 0.02)),
                                           self.cube(position=(0.51, 0.0, 0.02))])
        self.assertEqual(len(snapshot["tracks"]), 2)

    def test_lost_track_is_discarded_and_rediscovery_gets_new_id(self):
        old = self.observe("cam-a", [self.cube()])["tracks"][0]["object_id"]
        self.now += 0.6
        self.observe("cam-a", [])
        self.assertFalse(self.board.tracks)
        new = self.observe("cam-a", [self.cube()])["tracks"][0]["object_id"]
        self.assertNotEqual(old, new)

    def test_conflicting_cameras_drop_track_and_rediscovery_gets_new_id(self):
        original = self.observe("cam-a", [self.cube(position=(0.0, 0.0, 0.02))])["tracks"][0]
        self.now += 0.1
        self.observe("cam-a", [self.cube(position=(0.01, 0.0, 0.02))])
        result = self.observe("cam-b", [self.cube(position=(0.11, 0.0, 0.02))])
        self.assertFalse(result["tracks"])
        self.now += 0.1
        new = self.observe("cam-a", [self.cube(position=(0.01, 0.0, 0.02))])["tracks"][0]["object_id"]
        self.assertNotEqual(new, original["object_id"])

    def test_below_threshold_fused_quality_drops_current_track_immediately(self):
        old = self.observe("cam-a", [self.cube()])["tracks"][0]["object_id"]
        result = self.observe("cam-a", [self.cube(quality=0.2)])
        self.assertFalse(result["tracks"])
        new = self.observe("cam-a", [self.cube()])["tracks"][0]["object_id"]
        self.assertNotEqual(old, new)

    def test_progress_and_operation_success_require_stable_observed_stack(self):
        operation = self.board.start_operation("human-a", "blue")
        self.observe("cam-a", [self.cube()])
        self.now += 0.2
        middle = self.observe("cam-a", [self.cube()])
        self.assertEqual(middle["progress"]["blue"], 0)
        self.now += 0.21
        result = self.observe("cam-a", [self.cube()])
        self.assertEqual(result["progress"]["blue"], 1)
        current = next(item for item in result["operations"] if item["operation_id"] == operation["operation_id"])
        self.assertEqual(current["status"], "succeeded")

    def test_correct_placement_waits_for_fresh_stability_evidence_without_false_fail(self):
        first = self.observe("cam-a", [self.cube()])
        self.assertEqual(first["tracks"][0]["status"], "available")
        self.now += 0.41
        stale = self.board.poll()
        self.assertEqual(stale["progress"]["blue"], 0)
        self.assertEqual(stale["tracks"][0]["status"], "available")
        fresh = self.observe("cam-a", [self.cube()])
        self.assertEqual(fresh["progress"]["blue"], 1)

    def test_upper_layer_waits_for_support_to_be_verified(self):
        lower, upper = self.cube(), self.cube(position=(0.0, 0.0, 0.06))
        self.observe("cam-a", [lower, upper])
        self.now += 0.3
        self.observe("cam-a", [self.cube(position=(0.015, 0.0, 0.02)), upper])
        self.now += 0.2
        snapshot = self.observe("cam-a", [self.cube(position=(0.015, 0.0, 0.02)), upper])
        self.assertEqual(snapshot["progress"]["blue"], 0)
        self.assertTrue(all(track["status"] == "available" for track in snapshot["tracks"]))
        self.now += 0.21
        snapshot = self.observe("cam-a", [self.cube(position=(0.015, 0.0, 0.02)), upper])
        self.assertEqual(snapshot["progress"]["blue"], 2)

    def test_slow_cumulative_motion_cannot_satisfy_stability_hold(self):
        self.observe("cam-a", [self.cube(position=(-0.02, 0.0, 0.02))])
        for index in range(1, 7):
            self.now += 0.1
            snapshot = self.observe("cam-a", [self.cube(position=(-0.02 + .006 * index, 0.0, 0.02))])
            self.assertEqual(snapshot["progress"]["blue"], 0)

    def test_manual_fail_uses_threshold_and_human_recovery_clears_fail(self):
        snapshot = self.observe("cam-a", [self.cube(position=(0.5, 0.0, 0.02))])
        object_id = snapshot["tracks"][0]["object_id"]
        self.board.manual_feedback("human-a", object_id, "fail", 0.4, "misplaced")
        self.assertEqual(self.board.tracks[object_id]["status"], "available")
        self.board.manual_feedback("human-b", object_id, "fail", 0.4, "confirmed")
        self.assertEqual(self.board.tracks[object_id]["status"], "fail")
        operation = self.board.recover_object("human-a", object_id)
        self.assertEqual(operation["status"], "processing")
        self.assertEqual(self.board.tracks[object_id]["status"], "processing")
        self.assertEqual(self.board.operations[operation["operation_id"]]["recovery_object_id"], object_id)
        self.assertEqual(self.board.poll()["tracks"][0]["status"], "processing")

    def test_concurrent_same_color_operations_consume_distinct_count_increase(self):
        first = self.board.start_operation("human-a", "blue")
        second = self.board.start_operation("human-b", "blue")
        self.observe("cam-a", [self.cube()])
        self.now += 0.41
        result = self.observe("cam-a", [self.cube()])
        by_id = {op["operation_id"]: op["status"] for op in result["operations"]}
        self.assertEqual(by_id[first["operation_id"]], "succeeded")
        self.assertEqual(by_id[second["operation_id"]], "processing")

    def test_stack_disappearance_and_restore_does_not_complete_new_operation(self):
        self.observe("cam-a", [self.cube()])
        self.now += .41
        self.observe("cam-a", [self.cube()])
        operation = self.board.start_operation("human-a", "blue")
        self.assertEqual(operation["baseline_count"], 1)
        self.assertEqual(operation["required_count"], 2)
        self.now += .6
        self.observe("cam-a", [])
        self.observe("cam-a", [self.cube()])
        self.now += .41
        restored = self.observe("cam-a", [self.cube()])
        self.assertEqual(restored["progress"]["blue"], 1)
        self.assertEqual(self.board.operations[operation["operation_id"]]["status"], "processing")
        stack = [self.cube(), self.cube(position=(0, 0, .06))]
        self.observe("cam-a", stack)
        self.now += .41
        self.observe("cam-a", stack)
        self.assertEqual(self.board.operations[operation["operation_id"]]["status"], "succeeded")

    def test_same_count_level_cannot_credit_two_concurrent_operations(self):
        first = self.board.start_operation("human-a", "blue")
        second = self.board.start_operation("human-b", "blue")
        self.observe("cam-a", [self.cube()])
        self.now += .41
        self.observe("cam-a", [self.cube()])
        self.assertEqual(self.board.operations[first["operation_id"]]["status"], "succeeded")
        self.now += .6
        self.observe("cam-a", [])
        self.observe("cam-a", [self.cube()])
        self.now += .41
        self.observe("cam-a", [self.cube()])
        self.assertEqual(self.board.operations[second["operation_id"]]["status"], "processing")

    def test_cancellation_releases_uncredited_count_level_for_later_operation(self):
        first = self.board.start_operation("human-a", "blue")
        second = self.board.start_operation("human-b", "blue")
        self.board.end_operation("human-a", first["operation_id"])
        self.board.review_operation("human-a", first["operation_id"], "cancel")
        self.assertEqual(self.board.operations[second["operation_id"]]["required_count"], 1)
        self.observe("cam-a", [self.cube()])
        self.now += .41
        self.observe("cam-a", [self.cube()])
        self.assertEqual(self.board.operations[second["operation_id"]]["status"], "succeeded")

    def test_cancellation_does_not_reuse_already_credited_later_level(self):
        first = self.board.start_operation("human-a", "blue")
        second = self.board.start_operation("human-b", "blue")
        third = self.board.start_operation("rizon4", "blue")
        self.board.end_operation("human-a", first["operation_id"])
        stack = [self.cube(), self.cube(position=(0, 0, .06))]
        self.observe("cam-a", stack)
        self.now += .41
        self.observe("cam-a", stack)
        self.assertEqual(self.board.operations[second["operation_id"]]["status"], "succeeded")
        self.board.review_operation("human-a", first["operation_id"], "cancel")
        self.board.poll()
        self.assertEqual(self.board.operations[third["operation_id"]]["required_count"], 3)
        self.assertEqual(self.board.operations[third["operation_id"]]["status"], "processing")

    def test_operations_timeout_and_manual_end_enter_review(self):
        self.board.operation_timeout_s = 1.0
        operation = self.board.start_operation("human-a", "green")
        self.now += 1.1
        result = self.board.poll()
        state = next(op for op in result["operations"] if op["operation_id"] == operation["operation_id"])
        self.assertEqual(state["status"], "awaiting_review")
        resumed = self.board.review_operation("human-b", operation["operation_id"], "resume")
        self.assertEqual(resumed["status"], "processing")

    def test_unconfigured_camera_frame_is_rejected(self):
        with self.assertRaises(ColorSortError):
            self.observe("cam-unconfigured", [self.cube()], frame="camera-local")

    def test_backend_applies_configured_camera_to_world_transform(self):
        board = ColorSortBoard(
            clock=lambda: self.now,
            camera_transforms={"cam-local": {"frame_id": "cam-local",
                                             "position": [1.0, 2.0, 3.0],
                                             "rotation": [0, 0, 0, 1]}})
        snapshot = board.submit_observations("camera-user", {
            "sensor_id": "cam-local", "frame_id": "cam-local", "observed_at_s": self.now,
            "detections": [self.cube(position=(0.1, 0.2, 0.3))]})
        self.assertEqual(snapshot["tracks"][0]["position"], [1.1, 2.2, 3.3])


class ColorSortTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_color_workflow_is_opt_in_and_broadcasts_over_existing_websocket(self):
        service = CollaborationServer()
        async with serve(service.handle, "127.0.0.1", 0) as server:
            uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with connect(uri) as socket:
                await socket.send(json.dumps({"protocol_version": 1, "type": "hello", "device_id": "human-a"}))
                self.assertEqual(json.loads(await socket.recv())["type"], "snapshot")
                await socket.send(json.dumps({"protocol_version": 1, "request_id": "read-1",
                                              "type": "color_sort_snapshot"}))
                snapshot = json.loads(await socket.recv())
                self.assertEqual(snapshot["type"], "color_sort_snapshot")
                await socket.send(json.dumps({"protocol_version": 1, "request_id": "start-1",
                                              "type": "color_operation_start", "color": "blue"}))
                ack = json.loads(await socket.recv())
                broadcast = json.loads(await socket.recv())
                self.assertEqual(ack["type"], "color_ack")
                self.assertEqual(ack["result"]["status"], "processing")
                self.assertEqual(broadcast["type"], "color_sort_snapshot")
                self.assertEqual(broadcast["operations"][0]["actor"], "human-a")


if __name__ == "__main__":
    unittest.main()
