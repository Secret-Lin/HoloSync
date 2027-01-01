"""Stack9 diagnostics only. Wrench telemetry never authorizes a command."""
import json
import math
from pathlib import Path
import queue
import threading
import time


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value):
    return isinstance(value, list) and len(value) == 6 and all(map(_number, value))


def _measurements(row, feedback):
    if (not _vector(feedback["ext_wrench_base_N_Nm"])
            or (feedback.get("ext_wrench_tcp_N_Nm") is not None and not _vector(feedback["ext_wrench_tcp_N_Nm"]))
            or any(not _number(row[key]) or row[key] < 0 for key in ("force_N", "torque_Nm"))
            or any(type(row[key]) is not bool for key in ("force_limit_hit", "torque_limit_hit"))
            or type(row["sample_id"]) is not int or row["sample_id"] < 1):
        raise ValueError("Invalid wrench measurements")


def validate_wrench_trigger(row):
    """Validate the original sample, never substitute a later diagnostic read."""
    if (row.get("reason") != "wrench_limit" or not isinstance(row.get("trigger_feedback"), dict)
            or not (row.get("force_limit_hit") or row.get("torque_limit_hit"))
            or any(not _number(row[key]) or row[key] <= 0 for key in ("force_limit_N", "torque_limit_Nm"))):
        raise ValueError("Invalid wrench stop snapshot")
    _measurements(row, row["trigger_feedback"])


class WrenchLog:
    """Bounded single-producer writer. No disk I/O or JSON parsing in the SSH reader."""
    def __init__(self, path, capacity=4096):
        self.path = Path(path)
        self.pending = queue.Queue(maxsize=capacity)
        self.finished = threading.Event()
        self.received = self.samples = self.queue_overflow = self.missing_ids = 0
        self.errors = self.last_id = 0
        self.max_queue_ms = self.max_parse_ms = self.max_write_ms = 0.
        self.slowest_start_perf_s = None
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="Stack9-wrench")
        self.thread.start()

    def submit(self, stamp, payload):
        self.received += 1
        try:
            self.pending.put_nowait((stamp, payload, time.perf_counter()))
        except queue.Full:
            self.queue_overflow += 1

    def _failure(self, exc):
        self.errors += 1
        if self.error is None:
            self.error = f"{type(exc).__name__}: {exc}"

    def _run(self):
        try:
            with self.path.open("x", encoding="utf8", buffering=1) as stream:
                while not self.finished.is_set() or not self.pending.empty():
                    try:
                        stamp, payload, queued = self.pending.get(timeout=.05)
                    except queue.Empty:
                        continue
                    start = time.perf_counter()
                    self.max_queue_ms = max(self.max_queue_ms, (start-queued)*1000)
                    try:
                        row = json.loads(payload)
                        if (not isinstance(row, dict) or type(row["seq"]) is not int or row["seq"] < 0
                                or any(type(row[k]) is not int or row[k] <= 0 for k in ("guest_ns", "guest_unix_ns"))
                                or any(not isinstance(row[k], str) or not row[k] for k in ("stage", "read_phase"))):
                            raise ValueError("Invalid wrench sample metadata")
                        _measurements(row, row)
                        if row["sample_id"] <= self.last_id:
                            raise ValueError("Repeated or out-of-order wrench sample")
                        row["host_receive_perf_s"] = stamp
                        line = json.dumps(row, allow_nan=False, separators=(",", ":"))
                    except (KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
                        self._failure(exc)
                        continue
                    parsed = time.perf_counter()
                    self.max_parse_ms = max(self.max_parse_ms, (parsed-start)*1000)
                    stream.write(line + "\n")
                    ms = (time.perf_counter()-parsed)*1000
                    if ms >= self.max_write_ms:
                        self.max_write_ms = ms
                        self.slowest_start_perf_s = parsed
                    self.samples += 1
                    self.missing_ids += row["sample_id"] - self.last_id - 1
                    self.last_id = row["sample_id"]
        except OSError as exc:
            self._failure(exc)

    def close(self):
        # Only called after the control session ends. A blocked disk cannot hold
        # up the stop acknowledgement or prevent writing the session result.
        self.finished.set()
        self.thread.join(timeout=2.)
        if self.thread.is_alive():
            self._failure(TimeoutError("Wrench writer did not finish within 2 s"))
        return dict(path=str(self.path), received=self.received, samples=self.samples,
                    max_queue_ms=self.max_queue_ms, max_parse_ms=self.max_parse_ms,
                    max_write_ms=self.max_write_ms, slowest_start_perf_s=self.slowest_start_perf_s,
                    dropped=self.received-self.samples, missing_ids=self.missing_ids,
                    queue_overflow=self.queue_overflow, errors=self.errors, error=self.error)
