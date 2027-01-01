"""Optional low-rate D1 visibility evidence, local to one camera process.

Native RGB and the detector's valid depth samples have different pixel grids.
The PNG encodes optical Z in mm on the depth grid, zero for invalid samples.
These subsampled, lossy-color images aren't a full-rate detector replay.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from queue import Full, Queue
import re
import threading
import time

import cv2
import numpy as np


def _save(path, data, params):
    # imencode + pathlib also handles non-ASCII session paths on Windows.
    ok, encoded = cv2.imencode(path.suffix, data, params)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


class EvidenceWriter:
    """One producer, one bounded JPEG/PNG writer. No image traffic over IPC."""

    def __init__(self, directory, sensor_id, hz):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", sensor_id) or not 0 < hz <= 30:
            raise ValueError("Invalid D1 evidence sensor ID or sample rate")
        self.sensor_id, self.hz = sensor_id, hz
        self.folder = Path(directory) / sensor_id
        self.folder.mkdir(parents=True, exist_ok=False)
        self.log = (self.folder / "frames.jsonl").open("x", encoding="utf8", buffering=1)
        self.queue = Queue(maxsize=2)
        self.start, self.index = None, -1
        self.counts = Counter(saved=0, queue_full=0, missed_intervals=0, write_errors=0)
        self.last_error = None
        self.timing = dict(peak_queue_ms=0., peak_write_ms=0.)
        self.thread = threading.Thread(target=self._run, daemon=True, name="D1-"+sensor_id)
        self.thread.start()

    def submit(self, frame, *, raw_depth=None):
        # CameraFrame owns the arrays. Retaining them here is sufficient even
        # after the worker clears its references before sending detections.
        stamp = frame.observed_at_s
        if self.start is None:
            self.start = stamp
        index = math.floor((stamp - self.start) * self.hz + 1e-6)
        if index <= self.index:
            return
        self.counts["missed_intervals"] += index - self.index - 1
        self.index = index
        meta = {k: v for k, v in frame.metadata.items() if k not in ("stage_perf_s", "_camera_perf")}
        row = dict(sensor_id=self.sensor_id, interval=index, observed_at_s=stamp,
                   sequence=frame.sequence, received_at_s=frame.received_at_s,
                   source=meta, queue_drops_so_far=self.counts["queue_full"])
        try:
            # Keep the owned native Z16 grid, not the sparse projection. Do
            # not convert megapixels on the producer, even on an archive tick.
            depth = frame.depth if raw_depth is None else (raw_depth, meta["depth_units_m"])
            self.queue.put_nowait((time.perf_counter(), row, frame.native_color_rgb, depth))
        except Full:
            self.counts["queue_full"] += 1

    def _write(self, row, rgb, depth):
        key = f"{row['interval']:07d}_{row['sequence']}"
        row.update(native_rgb=key+".jpg")
        _save(self.folder / row["native_rgb"], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
              [cv2.IMWRITE_JPEG_QUALITY, 90])
        if depth is not None:
            row["depth_mm"] = key+".png"
            if isinstance(depth, tuple):
                raw, units = depth
                depth = np.multiply(raw, units, dtype=np.float32)
                depth[raw == 65535] = 0.
            z = np.where(np.isfinite(depth) & (depth > 0) & (depth <= 65.535), depth, 0.)
            mm = np.rint(z * 1000.).astype(np.uint16)
            _save(self.folder / row["depth_mm"], mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        self.log.write(json.dumps(row, allow_nan=False)+"\n")

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            submitted, row, rgb, depth = item
            start = time.perf_counter()
            row["archive_queue_ms"] = (start-submitted)*1000.
            self.timing["peak_queue_ms"] = max(self.timing["peak_queue_ms"], row["archive_queue_ms"])
            try:
                self._write(row, rgb, depth)
                self.counts["saved"] += 1
            except Exception as exc:
                self.counts["write_errors"] += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                elapsed = (time.perf_counter()-start)*1000.
                if elapsed > self.timing["peak_write_ms"]:
                    self.timing.update(peak_write_ms=elapsed, slowest_start_perf_s=start,
                                       slowest_sequence=row["sequence"])
                del item, row, rgb, depth

    def close(self):
        self.queue.put(None)
        self.thread.join()
        self.log.close()
        summary = dict(sensor_id=self.sensor_id, requested_hz=self.hz,
                       intervals=self.index+1, **self.counts, last_error=self.last_error, timing=self.timing,
                       note="Native RGB JPEG; depth streams additionally save optical Z PNG in mm, 0 invalid.")
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
