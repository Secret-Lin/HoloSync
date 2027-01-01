"""Sample-driven Quest/OTS holds. Live cues and replay refer to the same exposures."""
from collections import deque
import math
import threading

from .calibration import _quat_angle, average_transforms, fit_device_clock
from .spatial import RigidTransform


EYE_SAMPLES = 48
MIN_OTS_SAMPLES = 32
MIN_TURN_DEG = 8.


def _steady(poses, name):
    mean = average_transforms(poses)
    mm = [1000 * math.dist(p.position, mean.position) for p in poses]
    deg = [math.degrees(_quat_angle(p.rotation, mean.rotation)) for p in poses]

    def rms(values):
        return math.sqrt(sum(v*v for v in values) / len(values))

    if rms(mm) > .8 or max(mm) > 2. or rms(deg) > .15 or max(deg) > .4:
        raise ValueError(f"Steady {name} | spread RMS {rms(mm):.2f} mm, {rms(deg):.3f} deg")
    return mean


def _turn(previous, current, name="OTS"):
    if previous is None:
        return
    angle = math.degrees(_quat_angle(previous.rotation, current.rotation))
    if angle < MIN_TURN_DEG:
        raise ValueError(f"Change orientation | {name} {angle:.1f} deg from last, need {MIN_TURN_DEG:g}+ deg")


class QuestHolds:
    """UDP writer feeds native Quest samples. Only the main loop evaluates and signals."""

    def __init__(self):
        self.lock = threading.Lock()
        self.identity = self.error = None
        self.eyes = deque(maxlen=EYE_SAMPLES)
        self.sync = []
        self.previous_marker = self.previous_eye = None
        self.end = -math.inf
        self.count = 0
        self.status = "Waiting for Quest"

    def feed(self, row):
        with self.lock:
            key = tuple(row.get(k) for k in ("device_id", "session_id", "world_id"))
            if not all(key) or self.identity not in (None, key):
                self.error = "Quest device, session or local world changed. Restart calibration."
                return
            self.identity = key
            if row["type"] == "sync_result":
                rtt = (row["device_receive"] - row["device_send"]) - (row["host_send"] - row["host_receive"])
                if -.002 <= rtt <= .05:
                    self.sync.append(row)
            elif row.get("tracking_valid") is not True:
                self.eyes.clear()
            else:
                self.eyes.append(row)

    def poll(self, source, now):
        with self.lock:
            if self.error:
                raise ValueError(self.error)
            eyes, sync = tuple(self.eyes), tuple(self.sync)
        try:
            history = source.history(now)
            if len(eyes) < EYE_SAMPLES:
                raise ValueError(f"Quest tracked samples {len(eyes)}/{EYE_SAMPLES}")
            clock = fit_device_clock(sync, .05)
            if now - sync[-1]["host_receive"] > 5 or clock["residual_rms_seconds"] > .001:
                raise ValueError("Waiting for fresh Quest clock fit within 1 ms")
            times = [clock["scale"] * p["local_time"] + clock["offset"] for p in eyes]
            if not -.01 <= now - times[-1] <= .2:
                raise ValueError("Waiting for fresh Quest tracking")
            if any(not 0 < b-a <= .1 for a, b in zip(times, times[1:])):
                raise ValueError("Quest pose gap or duplicate sample")
            # Reserve a native sample on either side for interpolation after the final clock fit.
            if times[0] <= self.end:
                raise ValueError("Change orientation and hold still")
            if not history or history[0]["exposure_perf_s"] > times[1] or history[-1]["exposure_perf_s"] < times[-2]:
                raise ValueError("Waiting for continuous OTS coverage of the Quest samples")
            markers = [p for p in history if times[1] <= p["exposure_perf_s"] <= times[-2]]
            if len(markers) < MIN_OTS_SAMPLES:
                raise ValueError("Waiting for synchronized OTS observations")
            # Distances and SO(3) angles are invariant under the Unity basis change.
            eye = _steady([RigidTransform(p["position_unity"], p["rotation_unity_xyzw"]) for p in eyes], "Quest")
            marker = _steady([RigidTransform(**p["pose"]) for p in markers], "OTS")
            _turn(self.previous_marker, marker)
            _turn(self.previous_eye, eye, "Quest")
        except ValueError as exc:
            self.status = str(exc)
            return None
        self.previous_marker, self.previous_eye = marker, eye
        self.end = markers[-1]["exposure_perf_s"]
        self.count += 1
        self.status = "Change orientation and hold still"
        return dict(number=self.count, start=markers[0]["exposure_perf_s"], end=self.end,
                    first_frame=markers[0]["frame"], last_frame=markers[-1]["frame"],
                    samples=len(markers), quest_samples=len(eyes), clock_rms_ms=1000*clock["residual_rms_seconds"])


def confirmed_holds(timed, records):
    """Recheck the recorded intervals with the final clock fit, without time-based segmentation."""
    holds = []
    for number, record in enumerate(records, 1):
        start, end = record["start"], record["end"]
        selected = [row for row in timed if start <= row[0] <= end]
        if (record["number"] != number or record["quest_samples"] != EYE_SAMPLES
                or len(selected) < MIN_OTS_SAMPLES or len(selected) != record["samples"]
                or selected[0][0] != start or selected[-1][0] != end
                or (holds and start <= holds[-1]["end"])
                or any(not 0 < b[0]-a[0] <= .05 for a, b in zip(selected, selected[1:]))):
            raise ValueError(f"Saved Quest hold {number} has missing, overlapping or invalid samples")
        marker = _steady([p[1] for p in selected], f"OTS hold {number}")
        eye = _steady([p[2] for p in selected], f"Quest hold {number}")
        _turn(holds[-1]["pair"][0] if holds else None, marker)
        holds.append(dict(start=start, end=end, samples=len(selected), rows=selected, pair=(marker, eye)))
    return holds
