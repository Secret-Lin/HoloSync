import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync.color_sort_calibration import measurement_template as camera_sheet
from holosync.workcell_registration import measurement_template as workcell_sheet
from holosync.rizon_registration import measurement_template as robot_sheet
from holosync.station_measurements import apply_measurements, prepare_camera_tags
from holosync.station_init import check_station
from tools.run_color_sort_hardware import main as run_hardware


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


class MeasuredStationWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "station.json"
        self.cfgfile = self.dir / "hardware.json"
        hw = json.loads(Path("configs/color_sort_hardware.30mm.example.json").read_text())
        hw["geometry_measured"] = True
        for i, target in enumerate(hw["targets"].values()):
            target.update(center=[.15 * i, .1], surface_z_m=0)
        hw["cameras"] = [hw["cameras"][0]]
        hw["cameras"][0]["serial"] = "1234567"
        save(self.cfgfile, hw)
        self.station = {"schema_version": 1, "hardware_config": "hardware.json", "headsets": [],
                        "ots_reference_id": "room-a", "robot": {"source_frame": "rizon_base",
                            "robot_serial": "test-robot", "registration": "robot.json"},
                        "measurements": {"robot": "rb.json", "workcell": "wc.json", "cameras": {"realsense-1": "cam.json"}}}
        save(self.path, self.station)
        points = [[0, 0, .5], [.21, 0, .5], [0, .22, .5], [-.1, .01, .68],
                  [.11, .12, .5], [-.12, .16, .61], [0, -.1, .75]]
        for template, filename, a, b in [(camera_sheet, "cam", "camera", "workcell"),
                                          (workcell_sheet, "wc", "workcell", "ots"),
                                          (robot_sheet, "rb", "robot", "ots")]:
            data = template()
            data.update(measurement_description="isolated software test", independent_validation=True,
                        points=[{"split": "fit" if i<4 else "validation", "id": str(i), a: p,
                                 b: [p[1]+.09, -p[0]+.3, p[2]]} for i,p in enumerate(points)])
            if a == "camera":
                data.update(serial="1234567", sensor_id="realsense-1")
            else:
                data["ots_reference_id"] = "room-a"
            if a == "robot":
                data.update(robot_serial="test-robot", tcp_id="probe", controller_frame_description="base",
                            source_frame="rizon_base")
            save(self.dir / (filename+".json"), data)

    def test_normal_entry_reuses_static_station_without_writing_or_opening_cameras(self):
        result = apply_measurements(self.path)
        self.assertFalse(result["errors"])
        self.assertEqual(set(result["applied"]), {"rizon", "workcell", "realsense-1"})
        config = self.cfgfile.read_bytes()
        self.assertTrue(check_station(self.path)["ready"])
        again = apply_measurements(self.path)
        self.assertEqual(set(again["unchanged"]), set(result["applied"]))
        self.assertEqual(config, self.cfgfile.read_bytes())
        with redirect_stdout(io.StringIO()), patch("tools.run_color_sort_hardware.run") as service:
            run_hardware(["--station", str(self.path), "--check-config"])
            service.assert_not_called()

    def test_partial_worksheets_reject_reference_and_preserve_prior_camera(self):
        valid = apply_measurements(self.path)
        self.assertFalse(valid["errors"])
        cfg = self.cfgfile.read_bytes()
        cam = json.loads((self.dir/"cam.json").read_text())
        cam["serial"] = "wrong"
        save(self.dir/"cam.json", cam)
        wc = json.loads((self.dir/"wc.json").read_text())
        wc["ots_reference_id"] = "previous-frame"
        save(self.dir/"wc.json", wc)
        save(self.dir/"rb.json", robot_sheet())
        result = apply_measurements(self.path)
        self.assertEqual(len(result["errors"]), 2)
        self.assertEqual(result["pending"], ["rizon"])
        self.assertEqual(self.cfgfile.read_bytes(), cfg)

    def test_preparing_tags_only_fills_unmeasured_or_identical_sheet(self):
        sheet = self.dir / "cam.json"
        old = json.loads(sheet.read_text())
        save(self.dir/"layout.json", {})
        with patch("tools.prepare_tag_camera_points.prepare_points", return_value=old):
            self.assertEqual(prepare_camera_tags(self.path, "realsense-1", self.dir/"layout.json", []), str(sheet))
            changed = dict(old, serial="changed")
            save(sheet, changed)
            with self.assertRaisesRegex(ValueError, "Preserving"):
                prepare_camera_tags(self.path, "realsense-1", self.dir/"layout.json", [])
            self.assertEqual(json.loads(sheet.read_text()), changed)
            save(sheet, camera_sheet())
            prepare_camera_tags(self.path, "realsense-1", self.dir/"layout.json", [])
            self.assertEqual(json.loads(sheet.read_text()), old)

    def test_unconfirmed_live_world_can_bootstrap_but_known_invalid_session_blocks(self):
        self.assertFalse(apply_measurements(self.path)["errors"])
        status = check_station(self.path)
        status.update(ready=False)
        session = {"component": "headset/hl2/session", "state": "world_required", "detail": "confirm current world"}
        status["checks"].append(session)
        with (patch("holosync.station_init.check_station", return_value=status),
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            run_hardware(["--station", str(self.path), "--check-config"])
            session["state"] = "action_required"
            with self.assertRaises(SystemExit):
                run_hardware(["--station", str(self.path), "--check-config"])
