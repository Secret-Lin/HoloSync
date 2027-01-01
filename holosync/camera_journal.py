"""Nonblocking, ordered Stack9 camera logs. No camera timestamps are produced here."""
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import threading
import time


class _Lines:
    """Minimal text stream for print(..., flush=True), owned by the vision loop."""

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name
        self.partial = ""

    def write(self, text):
        self.partial += text
        if "\n" in text:
            line, _, self.partial = self.partial.rpartition("\n")
            self.owner.submit(self.name, line + "\n")
        return len(text)

    def flush(self):
        if self.partial:
            line, self.partial = self.partial, ""
            self.owner.submit(self.name, line)
        self.check()

    def check(self):
        self.owner.check()


class CameraJournal:
    """One owner and one bounded writer for camera-status.log and tracks.jsonl.

    The live camera pipeline must never block on a write, including the periodic
    input rate print while fusion is paused. Opening files is preflighted before
    acquisition. A failed writer or exhausted queue fails the observer instead
    of silently losing its audit trail or falling back to synchronous I/O.
    """

    def __init__(self, path, *, capacity=512):
        self.path = Path(path)
        self.status = _Lines(self, self.path.name)
        self.tracks = _Lines(self, "tracks.jsonl")
        self.queue = queue.Queue(maxsize=capacity)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="stack9-camera-log", daemon=True)
        self.error = None
        self.peak_pending = self.submitted = 0
        self.stats = {}
        self.files = {}

    def __enter__(self):
        self.resources = ExitStack()
        try:
            for stream in (self.status, self.tracks):
                target = self.path.with_name(stream.name)
                self.files[stream.name] = self.resources.enter_context(target.open("x", encoding="utf8"))
                self.stats[stream.name] = dict(written=0, peak_queue_ms=0., peak_write_ms=0.)
            self.thread.start()
        except BaseException:
            self.resources.close()
            raise
        return self

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def submit(self, name, text):
        self.check()
        if self.stopping.is_set():
            raise RuntimeError("Camera journal closed")
        try:
            self.queue.put_nowait((time.perf_counter(), name, text))
        except queue.Full as exc:
            self.error = "Camera journal backlog exceeded capacity"
            raise RuntimeError(self.error) from exc
        self.submitted += 1
        self.peak_pending = max(self.peak_pending, self.queue.qsize())

    def _write(self, name, text):
        f = self.files[name]
        f.write(text)
        f.flush()

    def _run(self):
        try:
            with self.resources:
                while not self.stopping.is_set() or not self.queue.empty():
                    try:
                        stamp, name, text = self.queue.get(timeout=.02)
                    except queue.Empty:
                        continue
                    start = time.perf_counter()
                    self._write(name, text)
                    elapsed = (time.perf_counter()-start)*1000
                    stats = self.stats[name]
                    stats["written"] += 1
                    stats["peak_queue_ms"] = max(stats["peak_queue_ms"], (start-stamp)*1000)
                    if elapsed >= stats["peak_write_ms"]:
                        stats.update(peak_write_ms=elapsed, slowest_start_perf_s=start,
                                     slowest_record=stats["written"])
        except Exception as exc:
            self.error = self.error or f"Camera journal write failed: {exc}"

    def __exit__(self, typ, value, tb):
        try:
            if not self.error:
                self.status.flush()
                self.tracks.flush()
        finally:
            self.stopping.set()
            self.thread.join(timeout=4.)
        if self.thread.is_alive():
            self.error = self.error or "Camera journal drain timeout"
        elif sum(item["written"] for item in self.stats.values()) != self.submitted:
            self.error = self.error or "Camera journal incomplete"
        report = dict(submitted=self.submitted, peak_pending=self.peak_pending,
                      files={} if self.thread.is_alive() else self.stats, error=self.error)
        try:
            with self.path.with_name("camera-io.json").open("x", encoding="utf8") as f:
                json.dump(report, f, indent=2, allow_nan=False)
        except OSError as exc:
            self.error = self.error or f"Camera journal report failed: {exc}"
        if typ is None:
            self.check()
