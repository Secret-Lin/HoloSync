"""Exercise checkout resolution and errors without importing the optional backend."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync import research_fusion


class CheckoutTests(unittest.TestCase):
    def test_precedence(self):
        resolve = research_fusion.research_platform_path
        expected = Path(research_fusion.__file__).resolve().parents[1] / "external/data_fusion"
        with patch.dict(os.environ, HOLOSYNC_RESEARCH_PLATFORM_PATH=""):
            self.assertEqual(resolve(), expected.resolve())
        with patch.dict(os.environ, HOLOSYNC_RESEARCH_PLATFORM_PATH="alternative"):
            self.assertEqual(resolve(), Path("alternative").resolve())
            self.assertEqual(resolve("chosen"), Path("chosen").resolve())

    def test_reject_missing_and_legacy_checkouts_before_importing_native_code(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "git submodule update"):
                research_fusion._load(root)
            (root / "managers").mkdir()
            (root / "managers/fusion_manager.py").touch()
            with self.assertRaisesRegex(RuntimeError, "pose_consensus"):
                research_fusion._load(root)

    def test_missing_gtsam_restores_interpreter_state(self):
        original = sys.path[:], sys.dont_write_bytecode
        missing = ModuleNotFoundError(name="gtsam")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for file in ("managers/fusion_manager.py", "core/pose_consensus.py"):
                (root / file).parent.mkdir()
                (root / file).touch()
            with patch.object(research_fusion, "_import_gtsam", side_effect=missing):
                with self.assertRaisesRegex(ModuleNotFoundError, "GTSAM") as failure:
                    research_fusion._load(root)
            self.assertEqual(failure.exception.name, "gtsam")
            self.assertEqual((sys.path, sys.dont_write_bytecode), original)
