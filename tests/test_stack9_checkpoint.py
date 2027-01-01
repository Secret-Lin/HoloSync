"""Offline-only stopped-session tests. No SDK, guest, camera or motion."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync.stack9_checkpoint import load_checkpoint, write_checkpoint, invalidate_checkpoint
from holosync.stack9_incremental import ReviewState
from holosync.station_init import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts/rgb_stack9/pick_20261217_203249_348739"


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.rig = self.folder/"rig.json"
        self.rig.write_bytes(b"{}")
        self.layout = dict(sites=[dict(id=f"S{i}") for i in range(1,5)],
                           world_reference_id="world", calibration_id="C", station_id="station",
                           observation_tolerance_m=dict(height=.009, planar=.010))
        self.registration = dict(world="world", serial="arm", tool_id="tool", correction_ots_mm=[1.,2.,3.])
        write_json(self.folder/"images/manifest.json",dict(mode="run", layout=self.layout,
                   rig_path=str(self.rig),rig_sha256=sha256(self.rig.read_bytes()).hexdigest(),
                   config=dict(observer_rig_path=str(self.rig))))
        write_json(self.folder/"preflight.json",dict(task="stack9_trial",mode="run",
                   source="live_checkpoint_review",stack_layout=self.layout,registration=self.registration))
        self.rdk = []
        for part,kind in enumerate(["station-start","station-open","station-resume"], start=1):
            for event in ("opening","begin","end","receipt"):
                self.rdk.append(dict(event=event,segment=part,kind=kind,local_pid=3,verified=True,
                                     status="STOP_CONFIRMED",exit_code=0,monotonic_s=len(self.rdk)))
        self.end = dict(event="closed",monotonic_s=21.,segment=3,local_pid=3,process_exit_code=0,bye=True)
        self.stop = dict(state="HUMAN_TAKEOVER",stop_location="station Home",attempt=1,
                         entry_authorized=False,monotonic_s=17.)
        self.cancel = dict(state="CANCELLED",monotonic_s=19.)
        self.logs()
        tracks = [dict(color=c,object_id=f"{c}-{j}",xyz_mm=[j*100,i*30,1.],measured_at_s=14.,
                       visible=True,measured_handle="old-camera-id")
                  for i,c in enumerate(("red","green","blue")) for j in range(4)]
        tracks[0]["verified_red"] = dict(xyz_mm=[0.,0.,1.],observed_at_s=14.)
        self.state = ReviewState(dict(observed_at_s=15.,tracks=tracks,observations_per_position=[7]*12,
                                      completed_stacks={"S4":"prior"},human_reviews={"S1":"old"}),
                                 holds=[dict(region="unbound",color="red",xyz_mm=[100.,25.,14.],
                                             observed_at_s=16.)])

    def logs(self,closed=False):
        rdk = self.rdk+([self.end] if closed else [])
        events = [self.stop]+([self.cancel] if closed else [])
        for name, rows in (("rdk-link",rdk),("takeover",events)):
            (self.folder/f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))

    def save(self):
        return write_checkpoint(self.folder,self.layout,self.registration,self.state)

    def load(self):
        return load_checkpoint(self.folder,self.layout,self.registration,rig_path=self.rig)

    def test_only_immutable_history_and_conflicts_cross_sessions(self):
        before = deepcopy(self.state)
        file = self.save()
        self.assertEqual(file,self.folder/"checkpoint.json")
        self.assertEqual(before,self.state)
        self.logs(True)
        result = self.load()
        self.assertFalse(result["motion_authorized"] or result["entry_authorized"])
        self.assertEqual(result["holds"],self.state.holds)
        self.assertEqual(result["evidence"]["prior_hits"],[7]*12)
        self.assertEqual(result["evidence"]["verified_red"],{"red-0":self.state.inventory["tracks"][0]["verified_red"]})
        self.assertEqual(result["inventory"]["observations_per_position"],[0]*12)
        self.assertEqual(result["inventory"]["observed_at_s"],15.)
        self.assertNotIn("completed_stacks",result["inventory"])
        self.assertNotIn("human_reviews",result["inventory"])
        for t in result["inventory"]["tracks"]:
            self.assertFalse(t["visible"])
            self.assertEqual(t["evidence"],"held_obstacle")
            self.assertEqual(t["measured_at_s"],14.)
            self.assertNotIn("verified_red",t)
            self.assertNotIn("measured_handle",t)

    def test_rejects_changed_station_rig_tool_or_layout(self):
        self.save()
        self.logs(True)
        for key,value in [("calibration_id","D"),("station_id","station02"),
                          ("sites",self.layout["sites"][::-1])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                load_checkpoint(self.folder,dict(self.layout,**{key:value}),self.registration)
        for key,value in [("serial","arm2"),("tool_id","new"),("correction_ots_mm",[1.,2.,2.])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                load_checkpoint(self.folder,self.layout,dict(self.registration,**{key:value}))
        self.rig.write_bytes(b'{"changed":true}')
        with self.assertRaises(ValueError):
            self.load()

    def test_unfinished_or_changed_motion_invalidates_even_if_stop_looks_valid(self):
        self.save()
        with self.assertRaises(ValueError):
            self.load()
        self.logs(True)
        self.end["bye"] = False
        self.logs(True)
        with self.assertRaises(ValueError):
            self.load()
        self.end["bye"] = True
        self.rdk[-1]["verified"] = False
        self.logs(True)
        with self.assertRaises(ValueError):
            self.load()
        self.rdk[-1]["verified"] = True
        self.rdk.extend([dict(r,segment=4,monotonic_s=r["monotonic_s"]+4) for r in self.rdk[-4:]])
        self.end["segment"] = 4
        self.logs(True)
        with self.assertRaises(ValueError):
            self.load()

    def test_missing_changed_or_superseded_evidence_rejected(self):
        path = self.save()
        self.logs(True)
        old = read_json(path)
        edited = deepcopy(old)
        edited["candidate"]["holds"].clear()
        write_json(path,edited,replace=True)
        with self.assertRaises(ValueError):
            self.load()
        write_json(path,old,replace=True)
        self.stop["attempt"] = 2
        self.logs(True)
        with self.assertRaises(ValueError):
            self.load()
        self.stop["attempt"] = 1
        self.logs(True)
        invalidate_checkpoint(self.folder)
        with self.assertRaises(ValueError):
            self.load()

    def test_no_snapshot_on_pending_release_ambiguous_map_or_conflict(self):
        original = deepcopy(self.state)
        for key in ("pending","conflict"):
            setattr(self.state,key,{"active":True})
            with self.assertRaises(ValueError):
                self.save()
            self.state = deepcopy(original)
        self.state.inventory["tracks"][0]["xyz_mm"] = list(self.state.inventory["tracks"][1]["xyz_mm"])
        with self.assertRaises(ValueError):
            self.save()
        self.assertFalse((self.folder/"checkpoint.json").exists())

    def test_does_not_accept_an_offline_run(self):
        path = self.folder/"preflight.json"
        write_json(path,dict(read_json(path),source="offline_replay"),replace=True)
        with self.assertRaises(ValueError):
            self.save()

    @unittest.skipUnless((ARCHIVE/"tracks.jsonl").is_file(),"Requires original Stack9 Home handoff")
    def test_never_use_prior_snapshot_to_skip_unsafe_stop_or_pending_release(self):
        from holosync import stack9_checkpoint as module
        pre = read_json(ARCHIVE/"preflight.json")
        original = module._read
        faults = [("review_02/preflight.json", {"pending_placement":{"site":"S4"}}),
                  ("move_01_S4_blue/camera_result.json", {"placement_seen":False}),
                  ("station_02/work/motion-result.json", {"acknowledged":["START","CLOSE"]}),
                  ("motion-result.json", {"clean_handoff_stop":False}),
                  ("images/manifest.json", {"source_sha256":{"holosync/stack9_checkpoint.py":"present"}})]
        for file,fields in faults:
            def changed(root,name):
                row = original(root,name)
                return dict(row,**fields) if name == file else row
            with self.subTest(file=file),patch.object(module,"_read",side_effect=changed),self.assertRaises(ValueError):
                load_checkpoint(ARCHIVE,pre["stack_layout"],pre["registration"])

    @unittest.skipUnless((ARCHIVE/"tracks.jsonl").is_file(),"Requires original Stack9 Home handoff")
    def test_imports_last_corroborated_camera_map_and_all_later_conflicts(self):
        pre = read_json(ARCHIVE/"preflight.json")
        last = read_json(ARCHIVE/"review_02/preflight.json")
        earlier = read_json(ARCHIVE/"review_01/preflight.json")["inventory_evidence"]
        loaded = load_checkpoint(ARCHIVE,pre["stack_layout"],pre["registration"])
        self.assertEqual(loaded["evidence"]["legacy_review"],"review_01")
        self.assertEqual(loaded["holds"],last["held_conflicts"])
        self.assertEqual(len(loaded["holds"]),7)
        self.assertEqual(loaded["evidence"]["prior_hits"],earlier["observations_per_position"])
        for p,q in zip(loaded["inventory"]["tracks"],earlier["tracks"],strict=True):
            self.assertEqual(p["xyz_mm"],q["xyz_mm"])
            self.assertEqual(p["measured_at_s"],q["measured_at_s"])
            self.assertFalse(p["visible"])
