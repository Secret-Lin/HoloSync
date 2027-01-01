"""Exercise the motion logger using a stalled writer and no physical devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from holosync.stack9_state_log import MotionStateLog


class StateLogTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/"states.jsonl"

    def block_writer(self, log):
        waiting, release = threading.Event(), threading.Event()
        write = log.stream.write

        def stall(text):
            waiting.set()
            if not release.wait(timeout=2):
                raise TimeoutError("producer blocked on writer")
            return write(text)

        log.stream.write = stall
        log(dict(seq=1))
        self.assertTrue(waiting.wait(1.))
        return release

    def test_producer_does_not_wait_for_disk_and_rows_are_frozen(self):
        with MotionStateLog(self.path) as log:
            release = self.block_writer(log)
            try:
                row = dict(seq=0, tcp=[0.])
                for seq in range(2,203):
                    row["seq"] = seq
                    row["tcp"][0] = seq
                    log(row)
                self.assertEqual(log.written,0)
            finally:
                release.set()
            report = log.finish()
            self.assertIsNone(report["error"])
            self.assertEqual(report["written"],202)
            self.assertIs(log.finish(), report)
        data = [json.loads(s) for s in self.path.read_text().splitlines()]
        self.assertEqual([r["seq"] for r in data], list(range(1,203)))
        self.assertEqual(data[1]["tcp"], [2])

    def test_backlog_fails_instead_of_overwriting(self):
        with MotionStateLog(self.path,capacity=1) as log:
            release = self.block_writer(log)
            try:
                log(dict(seq=2))
                with self.assertRaisesRegex(ValueError,"backlog"):
                    log(dict(seq=3))
            finally:
                release.set()
            self.assertIn("backlog",log.finish()["error"])

    def test_last_write_error_cannot_approve_completion(self):
        with self.assertRaisesRegex(ValueError,"disk error"):
            with MotionStateLog(self.path) as log:
                with patch.object(log.stream,"write",side_effect=OSError("disk error")):
                    log(dict(seq=1))
                    log.writer.join(timeout=1.)
                    self.assertFalse(log.writer.is_alive())
                    with self.assertRaisesRegex(ValueError,"disk error"):
                        log(dict(seq=2))

    def test_exclusive_creation_and_invalid_pose(self):
        with MotionStateLog(self.path) as log:
            with self.assertRaises(ValueError):
                log(dict(seq=1,tcp=[float("nan")]))
            self.assertEqual(log.finish()["submitted"],0)
        with self.assertRaises(FileExistsError):
            with MotionStateLog(self.path):
                self.fail("overwrote a state log")
