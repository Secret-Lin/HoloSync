"""Keep ordered Stack9 logs off the host heartbeat's disk path."""
from contextvars import ContextVar
import json
from pathlib import Path
import queue
import threading
import time


_audit = ContextVar("stack9_motion_audit", default=None)


def current_audit():
    """Only the segment owner is a producer. Never route camera threads here."""
    log = _audit.get()
    return log if log is not None and not log.finished.is_set() else None


class MotionAudit:
    """One bounded segment journal for text, JSONL and link events.

    File creation for required artifacts is preflighted before BEGIN. Errors
    are latched, never raised from emit/STOP logging. The session checks them
    before dispatch and drains after stop, before granting the next segment.
    """
    def __init__(self, folder, *, capacity=4096):
        self.folder = Path(folder)
        self.pending = queue.Queue(maxsize=capacity)
        self.finished = threading.Event()
        self.writer = threading.Thread(target=self._run, name="stack9-audit", daemon=True)
        self.streams = {}
        self.failure = self.report = None
        self.submitted = self.written = self.peak = 0
        self.max_write_ms = self.max_queue_ms = self.max_enqueue_ms = 0.
        self.files = {}

    def __enter__(self):
        self.writer.start()
        self.token = _audit.set(self)
        return self

    def prepare(self, *names):
        if self.submitted or self.finished.is_set():
            raise RuntimeError("Prepare all motion logs before the first submission")
        for name in names:
            self.streams[name] = (self.folder / name).open("x", encoding="utf8")

    def line(self, name, text, *, append=False):
        if self.failure or self.finished.is_set():
            self.failure = self.failure or "Audit log already closed"
            return
        start = time.perf_counter()
        try:
            self.pending.put_nowait((start, name, text + "\n", append))
        except queue.Full:
            self.failure = "Motion audit backlog exceeded capacity"
            return
        self.submitted += 1
        self.peak = max(self.peak, self.pending.qsize())
        self.max_enqueue_ms = max(self.max_enqueue_ms, (time.perf_counter()-start)*1000)

    def jsonl(self, name, row, *, append=False):
        # Freeze mutable views before the next camera/robot sample can change them.
        self.line(name, json.dumps(row, allow_nan=False), append=append)

    def _write_item(self, name, line, append):
        if name not in self.streams:
            path = Path(name) if append else self.folder / name
            self.streams[name] = path.open("a" if append else "x", encoding="utf8")
        stream = self.streams[name]
        stream.write(line)
        # Preserve live tailing of console, review and connection records.
        if append or str(name).endswith(".log") or name == "camera-checks.jsonl":
            stream.flush()

    def _run(self):
        try:
            while not self.finished.is_set() or not self.pending.empty():
                try:
                    stamp, name, line, append = self.pending.get(timeout=.02)
                except queue.Empty:
                    continue
                start = time.perf_counter()
                self._write_item(name, line, append)
                ms = (time.perf_counter()-start)*1000
                delay = (start-stamp)*1000
                self.max_queue_ms = max(self.max_queue_ms, delay)
                self.max_write_ms = max(self.max_write_ms, ms)
                key = Path(name).name if append else str(name)
                stats = self.files.setdefault(key, dict(written=0, max_queue_ms=0., max_write_ms=0.))
                stats["written"] += 1
                stats["max_queue_ms"] = max(stats["max_queue_ms"], delay)
                if ms >= stats["max_write_ms"]:
                    stats.update(max_write_ms=ms, slowest_start_perf_s=start, slowest_line=stats["written"])
                self.written += 1
        except Exception as exc:
            self.failure = self.failure or f"Motion audit write failed: {exc}"
        finally:
            for stream in self.streams.values():
                try:
                    stream.close()
                except Exception as exc:
                    self.failure = self.failure or f"Motion audit close failed: {exc}"

    def finish(self):
        if self.report is None:
            start = time.perf_counter()
            self.finished.set()
            self.writer.join(timeout=3.)
            alive = self.writer.is_alive()
            if alive or self.submitted != self.written:
                self.failure = self.failure or "Motion audit did not finish"
            self.report = dict(submitted=self.submitted, written=self.written,
                               peak_pending=self.peak, max_write_ms=self.max_write_ms,
                               max_queue_ms=self.max_queue_ms, max_enqueue_ms=self.max_enqueue_ms,
                               drain_ms=(time.perf_counter()-start)*1000,
                               files={} if alive else self.files, error=self.failure)
        return self.report

    def __exit__(self, typ, value, tb):
        try:
            if self.report is None and self.finish()["error"] and typ is None:
                raise ValueError(self.failure)
        finally:
            _audit.reset(self.token)


class HostTiming:
    """One monotonic clock for SSH reader arrival through synchronous pipe flush."""
    def __init__(self, audit):
        self.audit = audit
        self.row = self.previous = self.slowest = None
        self.counts = {}
        self.max_ms = {}
        self.index = 0

    def begin(self, received, line):
        now = time.perf_counter()
        self.index += 1
        self.received = received
        self.cursor = self.dequeued = now
        parts = line.split(" ", 3)
        event = parts[1] if parts[0] == "PK" and len(parts) > 1 else "OUTPUT"
        self.row = dict(index=self.index, event=event[:32], host_receive_perf_s=received,
                        queue_ms=(now-received)*1000)
        if event in ("STATE","DONE") and len(parts)>2:
            self.row["seq"] = parts[2][:16]
        if self.previous is not None:
            self.row["receive_gap_ms"] = (received-self.previous)*1000
        self.previous = received

    def mark(self, key):
        if self.row is not None:
            now = time.perf_counter()
            self.row[key] = (now-self.cursor)*1000
            self.cursor = now

    def sending(self, message):
        if self.row is not None:
            self.mark("pre_send_ms")
            self.row["reply"] = message.partition(" ")[0]
            self.row["before_send_ms"] = (self.cursor-self.received)*1000

    def end(self):
        row = self.row
        if row is None:
            return
        now = time.perf_counter()
        self.row = None
        row.update(handle_ms=(now-self.dequeued)*1000, total_ms=(now-self.received)*1000)
        event = row["event"]
        self.counts[event] = self.counts.get(event,0)+1
        for key,value in row.items():
            if key.endswith("_ms"):
                self.max_ms[key] = max(value, self.max_ms.get(key,0.))
        if self.slowest is None or self.slowest["total_ms"] < row["total_ms"]:
            self.slowest = row
        self.audit.jsonl("host-timing.jsonl",row)

    def summary(self):
        return dict(events=self.index, counts=self.counts, max_ms=self.max_ms, slowest=self.slowest)


class MotionStateLog:
    """One producer, one writer. No commands or replies go through this queue."""
    def __init__(self, path, *, capacity=2048):
        self.path = Path(path)
        self.pending = queue.Queue(maxsize=capacity)
        self.finished = threading.Event()
        self.writer = threading.Thread(target=self._write, name="stack9-state-log", daemon=True)
        self.failure = None
        self.report = None
        self.submitted = self.written = self.peak = 0
        self.max_write_ms = self.max_queue_ms = 0.
        self.slowest_start_perf_s = None

    def __enter__(self):
        # Opening the exclusive file must succeed before opening the session.
        self.stream = self.path.open("x", encoding="utf8")
        try:
            self.writer.start()
        except BaseException:
            self.stream.close()
            raise
        return self

    def __call__(self, row):
        if self.failure or self.finished.is_set():
            raise ValueError(self.failure or "State log already closed")
        # Freeze mutable pose fields on the caller, preserving the old JSON format.
        line = json.dumps(row, allow_nan=False) + "\n"
        try:
            self.pending.put_nowait((time.perf_counter(), line))
        except queue.Full as exc:
            self.failure = "State log backlog exceeded capacity"
            raise ValueError(self.failure) from exc
        self.submitted += 1
        self.peak = max(self.peak, self.pending.qsize())

    def _write(self):
        try:
            with self.stream as stream:
                while not self.finished.is_set() or not self.pending.empty():
                    try:
                        queued, line = self.pending.get(timeout=.02)
                    except queue.Empty:
                        continue
                    start = time.perf_counter()
                    stream.write(line)
                    ms = (time.perf_counter()-start)*1000
                    if ms >= self.max_write_ms:
                        self.max_write_ms = ms
                        self.slowest_start_perf_s = start
                    self.max_queue_ms = max(self.max_queue_ms, (start-queued)*1000)
                    self.written += 1
        except Exception as exc:
            self.failure = f"State log write failed: {exc}"

    def finish(self):
        # Called after the segment has stopped and before approving a new one.
        if self.report is None:
            self.finished.set()
            self.writer.join(timeout=3.)
            if self.writer.is_alive() or self.submitted != self.written:
                self.failure = self.failure or "State log did not finish"
            self.report = dict(submitted=self.submitted, written=self.written,
                               peak_pending=self.peak, max_write_ms=self.max_write_ms,
                               max_queue_ms=self.max_queue_ms, slowest_start_perf_s=self.slowest_start_perf_s,
                               error=self.failure)
        return self.report

    def __exit__(self, typ, value, tb):
        if self.report is None and self.finish()["error"] and typ is None:
            raise ValueError(self.failure)
