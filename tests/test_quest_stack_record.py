"""Archive fidelity, isolation, pose timing and backpressure. No robot or camera access."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from holosync.quest_stack_pose import QuestStackPose
from holosync.quest_stack_operator import QuestAudit
from holosync.quest_stack_record import QuestRecording, read_qcam
from holosync.spatial import RigidTransform
from tests.test_quest_color_sort import HOST, IDENTITY, packet, pose, qmeta
from tools.quest_stack_vision import QuestStackVision


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


class RecordingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.payload = packet(83)
        self.fields = dict(**IDENTITY, rgb_device_s=10.01, depth_device_s=10.02,
                           observed_at_s=30.01, received_at_s=30.12,
                           rgb_host_s=30.01, depth_host_s=30.02)

    def test_packet_rebuild_and_restarts(self):
        with QuestRecording(self.root) as rec:
            self.assertTrue(rec.frame(self.payload, **self.fields))
            self.assertTrue(rec.frame(self.payload, **dict(self.fields, session_id="new")))
            self.assertTrue(rec.frame(b"truncated", **self.fields))
            rec.panel({"stack9_operator":dict(paired=False, pair_code="secret")})
            rec.panel({"stack9_operator":dict(paired=True, phase="RUNNING", ticket="secret",
                         twin={"hit_m":[.2, .5, .05]}, prompt_id="secret")})
        self.assertEqual(rec.summary["frames_written"],2)
        self.assertEqual(rec.summary["frames_dropped"],1)
        f1,f2 = rows(rec.folder/"frames.jsonl")
        self.assertNotEqual(f1["rgb"],f2["rgb"])
        self.assertEqual(f2["session_id"],"new")
        self.assertNotIn("ots_from_world",f1)
        for row in [f1,f2]:
            self.assertEqual(read_qcam(rec.folder,row),self.payload)
            self.assertEqual(row["intrinsics_top_down"],[500,500,93,95])
            self.assertEqual((rec.folder/row["rgb"]).read_bytes()[:2],b"\xff\xd8")
            self.assertEqual((rec.folder/row["depth"]).read_bytes()[:4],b"DPT2")
        ev, = rows(rec.folder/"events.jsonl")
        self.assertIn("twin", ev["panel"])
        self.assertNotIn("secret", str(ev))
        with self.assertRaises(FileExistsError), QuestRecording(self.root):
            pass
        with self.assertRaises(ValueError):
            read_qcam(rec.folder,dict(f1,rgb="../bad.jpg"))

    def test_queue_saturation_does_not_block_or_suppress_interactions(self):
        rec = QuestRecording(self.root, max_frames=1)
        entered, release = threading.Event(), threading.Event()
        save = rec._save
        def stalled(*args):
            entered.set()
            self.assertTrue(release.wait(3))
            return save(*args)
        with patch.object(rec,"_save",stalled), rec:
            try:
                self.assertTrue(rec.frame(self.payload,**self.fields))
                self.assertTrue(entered.wait(2))
                self.assertFalse(rec.frame(self.payload,**self.fields))
                self.assertTrue(rec.event("accepted", decision="DONE"))
            finally:
                release.set()
        self.assertEqual(rec.summary["frames_dropped"],1)
        self.assertEqual(rec.summary["events_written"],1)
        self.assertIsNone(rec.summary["error"])

    def test_operator_audit_writer_stall_does_not_block_decisions_or_mutate_rows(self):
        entered, release = threading.Event(), threading.Event()
        output = []
        def stall(line):
            entered.set()
            release.wait(2)
            output.append(json.loads(line))
        with patch.object(Path, "open") as fake:
            fake.return_value.__enter__.return_value.write.side_effect = stall
            with QuestAudit(self.root) as audit:
                try:
                    self.assertTrue(audit.write(dict(event="qcam_link")))
                    self.assertTrue(entered.wait(1))
                    payload = dict(event="accepted", decision="DONE")
                    self.assertTrue(audit.write(payload))
                    payload["decision"] = "CANCEL"
                    self.assertEqual(output, [])
                finally:
                    release.set()
        self.assertEqual(output, [dict(event="qcam_link"), dict(event="accepted", decision="DONE")])
        self.assertFalse(audit.thread.is_alive())

    def test_disk_failure_reported_and_no_broken_index_row(self):
        with patch.object(QuestRecording,"_save",side_effect=OSError("Disk full")):
            with QuestRecording(self.root) as rec:
                rec.frame(self.payload,**self.fields)
        self.assertIn("Disk full",rec.summary["error"])
        self.assertFalse(rows(rec.folder/"frames.jsonl"))
        self.assertEqual(rec.summary["frames_dropped"],1)
        self.assertFalse(rec.frame(self.payload,**self.fields))

    def test_capture_freezes_candidate_at_both_exposures_without_fusion(self):
        binding = QuestStackPose.__new__(QuestStackPose)
        binding.spec = dict(**IDENTITY, calibration_id="display-only", ots_reference_id="lab",
                            rigid_body_id=6,body_name="Quest")
        binding.device_id = IDENTITY["device_id"]
        binding._marker_from_device = RigidTransform([-.04,0.,0.])
        binding._workcell_from_ots = np.eye(4)
        binding.source = Mock()
        history = [dict(frame=i+100,exposure_perf_s=30.+.03*i,tracking_epoch=5,marker_error=.0001,
                   pose=dict(position=[.14+i*.03,.3,.2], rotation=[0,0,0,1])) for i in range(2)]
        binding.source.history.return_value = history
        published = []
        with QuestRecording(self.root) as rec:
            service = QuestStackVision(HOST,HOST,None,.0295,device_connection=lambda _:None,
                                  publish=published.append,recording=rec,display_poses=binding)
            telemetry = service.telemetry
            for i,stamp in enumerate([10.,10.03]):
                p = pose(i+1,stamp,position_unity=[0.,0.,0.],rotation_unity_xyzw=[0.,0.,0.,1.],
                         pose_time_semantics="query_time_only")
                self.assertTrue(telemetry.accept_pose(p,HOST,stamp+20.))
            telemetry.fit = dict(scale=1.,offset=20.,residual_rms_seconds=.001)
            telemetry.last_sync = 30.11
            ctx = telemetry.context(30.12)
            meta = dict(qmeta(83,10.01),transmit_device_time_s=10.05)
            bundle = (0,None,True,self.payload,ctx,30.01,30.12,10.01,10.02,"qualified",None)
            service.camera.enqueue_capture(bundle,meta)
            self.assertIsNone(service.camera.pending[2])
            binding.source.history.side_effect = ValueError("No OTS bracket")
            service.camera.enqueue_capture(bundle,meta)
            history.clear()
            telemetry.head_poses.clear()
            self.assertFalse(service.status()["active"])
            self.assertFalse(published)
        first,missing = rows(rec.folder/"frames.jsonl")
        self.assertEqual(first["pose_source"],"candidate_display_only")
        self.assertEqual(first["pose_audit"]["depth"]["frames"],[100,101])
        np.testing.assert_allclose(np.array(first["ots_from_eye_at_rgb"])[:3,3],[.11,.30,.20])
        np.testing.assert_allclose(np.array(first["ots_from_eye_at_depth"])[:3,3],[.12,.30,.20])
        np.testing.assert_allclose(np.diag(first["ots_from_rgb_optical"]),[1,-1,-1,1])
        self.assertNotIn("ots_from_world",missing)
        self.assertIn("No OTS bracket",missing["pose_issue"])
        self.assertIn("world_from_eye_at_rgb",missing)
        self.assertEqual(rec.summary["frames_with_ots"],1)
