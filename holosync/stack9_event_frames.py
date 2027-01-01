"""Exact, camera-local exposures for Stack9 incident review.

The owner already copies both SDK buffers in RealSenseCamera. Keep references to
those immutable arrays, never to the CameraFrame that is cleared for transport.
Only the requested RGB timestamp goes to the worker. This is diagnostic evidence,
never an alternative source of motion clearance.
"""
import json
import math
from pathlib import Path
import re
import struct
import threading
from zipfile import BadZipFile

import numpy as np


def install_requests(cfg, ctx):
    """Install on the private spawn config, after all JSON/config copying."""
    opts = cfg.get("acquisition", {})
    if not opts.get("d1_evidence_dir") or not cfg.get("cameras"):
        return {}
    requests = {spec["sensor_id"]: ctx.Value("d", 0.) for spec in cfg["cameras"]}
    opts["_stack9_event_requests"] = requests
    return requests


def _captures(hit):
    times = (hit or {}).get("image_capture_times_s")
    if not isinstance(times, dict):
        return
    for sid, stamp in times.items():
        if (isinstance(sid, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", sid)
                and type(stamp) in (float, int) and 0 < stamp < math.inf):
            yield sid, float(stamp)


def request_frames(requests, hit):
    """Request once at the first latched incident, before its exposures expire."""
    sent = []
    for sid, stamp in _captures(hit):
        if sid in requests:
            requests[sid].value = stamp
            sent.append(sid)
    return tuple(sent)


def event_path(root, sid, stamp):
    # Exact order-preserving binary64 key. Rounded millisecond names can alias.
    return Path(root) / sid / "events" / (struct.pack(">d", stamp).hex() + ".npz")


def load_event_frames(root_images_folder, hit):
    """Return only complete exact matches. Missing views are not negative evidence."""
    result = {}
    for sid, stamp in _captures(hit):
        try:
            with (event_path(root_images_folder, sid, stamp).open("rb") as stream,
                  np.load(stream, allow_pickle=False) as event):
                meta = json.loads(str(event["metadata"].item()))
                if (event["sensor_id"].item() != sid or event["stamp"].item() != stamp
                        or not isinstance(meta, dict)
                        or meta.get("color_capture_monotonic_s", stamp) != stamp):
                    continue
                rgb = event["rgb"]
                raw = event["raw"] if "raw" in event else None
                if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
                        or (raw is not None and (raw.dtype != np.uint16 or raw.ndim != 2))):
                    continue
                result[sid] = rgb, raw, meta
        except (OSError, ValueError, KeyError, EOFError, TypeError, BadZipFile):
            continue
    return result


def _owned(array):
    # RealSenseCamera supplies a new owned array for every exposure. Also guard
    # against adapters returning strided or SDK-owned views.
    return array if array is None or array.flags.owndata else array.copy()


class EventFrames:
    """One 16-frame ring and one asynchronous disk writer per enabled sensor."""
    def __init__(self, root, sid, request):
        self.root, self.sid, self.request = root, sid, request
        self.cache = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="event-"+sid)
        self.thread.start()

    def remember(self, frame, raw=None):
        if frame.native_color_rgb is None or frame.sensor_id != self.sid:
            return
        stamp = frame.metadata.get("color_capture_monotonic_s", frame.observed_at_s)
        sample = _owned(frame.native_color_rgb), _owned(raw), dict(frame.metadata)
        with self.lock:
            self.cache[stamp] = sample
            if len(self.cache) > 16:
                del self.cache[next(iter(self.cache))]

    def _write(self, stamp, rgb, raw, meta):
        path = event_path(self.root, self.sid, stamp)
        path.parent.mkdir(exist_ok=True, parents=True)
        pending = path.with_suffix(".partial")
        payload = dict(sensor_id=self.sid, stamp=stamp, rgb=rgb,
                       metadata=json.dumps(meta, allow_nan=False))
        if raw is not None:
            payload["raw"] = raw
        with pending.open("wb") as stream:
            np.savez(stream, **payload)
        pending.replace(path)

    def _run(self):
        last = 0.
        while True:
            closing = self.stop.wait(.01)
            stamp = self.request.value
            if stamp > 0 and stamp != last:
                with self.lock:
                    sample = self.cache.get(stamp)
                if sample is not None:
                    try:
                        self._write(stamp, *sample)
                    except (OSError, ValueError, TypeError):
                        # A diagnostic write failure must never stall or reject
                        # a detection. Readers will see a missing exposure.
                        pass
                    last = stamp
                    del sample
            if closing:
                return

    def close(self):
        self.stop.set()
        self.thread.join()
        self.cache.clear()
