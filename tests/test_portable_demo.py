"""Deployment smoke checks independent of workstation captures."""
from pathlib import Path
import unittest

from tools.demo_stack12 import exercise


class PortableDemoTests(unittest.TestCase):
    def test_incremental_board_reopens_a_removed_layer(self):
        history, final = exercise(lambda _: None)
        self.assertEqual(history[8], (4, 4, 0))
        self.assertEqual(history[-3:], [(4, 4, 4), (4, 4, 3), (4, 4, 4)])
        self.assertEqual(final["stack9"]["status"], "COMPLETE")
        self.assertFalse(final["stack9"]["motion_authorized"])

    def test_unity_projects_reference_the_local_shared_package(self):
        import json
        folder = Path(__file__).resolve().parents[1] / "unity"
        for project in ("QuestProject", "HL2Project"):
            packages = folder / project / "Packages"
            manifest = json.loads((packages / "manifest.json").read_text("utf-8-sig"))
            ref = manifest["dependencies"]["com.holosync.core"]
            self.assertTrue(ref.startswith("file:"))
            package = (packages / ref[5:]).resolve()
            self.assertEqual(package, folder / "Packages/com.holosync.core")
            self.assertTrue((package / "package.json").is_file())
