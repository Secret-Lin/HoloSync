"""Numeric diagnostics upstream of multiview pairing. No camera or control I/O."""
from collections import Counter
import json
import time


def _peak(window, key, ms, perf_s, sequence=None):
    """Keep a bounded diagnostic per stage in each 3 s reporting window."""
    if ms is not None and (key not in window or ms > window[key]["ms"]):
        peak = window[key] = dict(ms=round(ms, 3), perf_s=perf_s)
        if sequence is not None:
            peak["sequence"] = sequence


class CameraRates:
    """Cumulative counts since worker warmup. Only accessed by the parent event loop."""

    def __init__(self, cameras, stream):
        self.stream = stream
        self.last_log = None
        self.paired = 0
        self.last_group_perf_s = None
        self.group_timeouts = 0
        self.group_peaks = {}
        self.sources = {
            cam.spec["sensor_id"]: dict(frames=0, first=None, last=None,
                                       rgb_sequence_gaps=0, worker_drops=0,
                                       unmatched=0, rejected=Counter(), peaks={})
            for cam in cameras
        }

    def receive(self, sensor, kind, payload, drops):
        src = self.sources[sensor]
        src["worker_drops"] += drops
        if kind == "rejected":
            src["rejected"][str(payload)[:120]] += 1
            return
        frame = payload[0]
        now = time.perf_counter()
        peaks = src["peaks"]
        metadata = getattr(frame, "metadata", {})
        stages = metadata.get("_camera_perf", {})
        for key in ("read", "detect", "depth_attach", "event_cache", "archive_submit", "previous_send"):
            _peak(peaks, key, stages.get(key), now, frame.sequence)
        _peak(peaks, "depth_project", metadata.get("parallel_depth_projection_ms"), now, frame.sequence)
        if "read_pipe_perf_s" in stages:
            received = stages["read_pipe_perf_s"]
            _peak(peaks, "pipe", (received-stages["before_send_perf_s"])*1000, now, frame.sequence)
            _peak(peaks, "dispatch", (now-received)*1000, now, frame.sequence)
        # A gap between packets does not alone prove a USB loss. Also record
        # worker backpressure, rejects and unmatched inputs separately.
        stamp = (frame.sequence, frame.observed_at_s)
        if src["last"] is None:
            src["first"] = stamp
        else:
            src["rgb_sequence_gaps"] += max(0, frame.sequence - src["last"][0] - 1)
            _peak(peaks, "exposure_gap", (frame.observed_at_s-src["last"][1])*1000,
                  now, frame.sequence)
        src["last"] = stamp
        src["frames"] += 1

    def accepted(self, observed):
        """Only for synchronized groups that passed the actual camera age gate."""
        now = time.perf_counter()
        _peak(self.group_peaks, "age", (time.monotonic()-observed)*1000, now)
        if self.last_group_perf_s is not None:
            _peak(self.group_peaks, "gap", (now-self.last_group_perf_s)*1000, now)
        self.last_group_perf_s = now

    def log(self, now, *, final=False):
        check = getattr(self.stream, "check", None)
        if check is not None:
            check()
        if self.last_log is None:
            self.last_log = now
        if not final and now - self.last_log < 3.:
            return
        self.last_log = now
        rows = {}
        for sensor, src in self.sources.items():
            elapsed = src["last"][1] - src["first"][1] if src["last"] else 0.
            rate = (src["frames"] - 1) / elapsed if elapsed > 0 else None
            rows[sensor] = dict(src, rgb_hz=round(rate, 2) if rate is not None else None)
        print(json.dumps(dict(event="camera_input_rates", final=final,
                              monotonic_s=now, perf_s=time.perf_counter(), paired=self.paired,
                              group_peaks=self.group_peaks, group_timeouts=self.group_timeouts,
                              sensors=rows),
                         separators=(",", ":")), file=self.stream, flush=True)
        self.group_peaks.clear()
        for src in self.sources.values():
            src["peaks"].clear()
