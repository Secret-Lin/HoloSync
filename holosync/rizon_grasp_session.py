"""Capture an already-held ball. Supervision remains in tools.rizon_session."""
from collections import Counter, deque
import json
import math
from pathlib import Path
import time

import numpy as np

from .rizon_ball import (Association, Pairing, candidates, flange_sample, MAX_PAIR_SKEW,
                         MAX_READ_BRACKET, MAX_STEP, MAX_FROM_SEED, MAX_RADIUS, MIN_RADIUS)
from .rizon_grasp_analysis import HoldTracker, analyze
from .station_init import read_json, write_json


def line_json(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n"


def read_lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(line_json(row))


class Recorder:
    # The supervisor records both ends of the guest read interval on this clock.
    telemetry_clock = staticmethod(time.perf_counter)

    def __init__(self, source, manifest, ots_log, robot_log, emit, *, on_hold=None):
        self.source = source
        self.ref, self.seed = manifest["ref"], manifest["seed"]
        self.ots_log, self.robot_log, self.emit = ots_log, robot_log, emit
        self.on_hold = on_hold
        self.matcher = Association(self.ref, self.seed)
        self.pairing = Pairing()
        self.holds = HoldTracker()
        self.recent = deque(maxlen=1024)
        self.pending = deque()
        self.started = self.last_good = None
        self.last_notice = -math.inf

    def tracked(self):
        row = self.source.latest()
        near, reason = candidates(row, self.ref)
        return (not reason and 0 <= self.telemetry_clock()-row["host_receive_perf_s"] <= .1
                and math.dist(near[0][1], self.seed) <= MAX_STEP)

    def start_capture(self):
        self.source.reset_buffer()
        if not self.tracked():
            raise ValueError("Ball or EE lock lost at FreeDrive activation")
        self.started = self.last_good = self.telemetry_clock()
        self.emit("One continuous grip. No IO. Hold 2-3 s for HOLD, then vary position/tilt. Enter stops.")

    def drain(self):
        for raw in self.source.drain():
            self.ots_log.write(line_json(raw))
            self.recent.append(self.matcher.add(raw))

    def consume(self, line, received, last_reply):
        sample = flange_sample(line, received, last_reply)
        self.robot_log.write(line_json(sample))
        self.drain()
        # Allow 200 ms of OTS transport plus the pairing radius without ever
        # sleeping on the heartbeat path. Replay includes the final tail too.
        self.pending.append(sample)
        while self.pending and received-self.pending[0]["read_perf_s"] >= .2+MAX_PAIR_SKEW:
            previous = self.pending.popleft()
            while self.recent and self.recent[0]["host_receive_perf_s"] < previous["read_perf_s"]-.05:
                self.recent.popleft()
            frames = sorted(self.recent, key=lambda f: f["pair_perf_s"])
            row = self.pairing.add(previous, frames, [f["pair_perf_s"] for f in frames])
            if row["valid"]:
                self.last_good = received
            hold = self.holds.add(row)
            if hold:
                self.emit(f"HOLD {self.holds.count:02d} | {hold['count']} pairs | change position or tilt")
                if self.on_hold is not None:
                    self.on_hold()
        if received-self.last_notice > 2:
            left = max(0, int(120-(received-self.started)))
            self.emit(f"{self.holds.count} holds | ~{left}s left | {self.holds.status}")
            self.last_notice = received
        if received-self.last_good > 8:
            raise ValueError("No reliable ball/flange pairs for 8 s. " + self.holds.status)
        return False


def reconstruct(manifest, raw_ots, robot):
    matcher = Association(manifest["ref"], manifest["seed"])
    frames = [matcher.add(r) for r in raw_ots]
    ordered = sorted(frames, key=lambda f: f["pair_perf_s"])
    times = [f["pair_perf_s"] for f in ordered]
    pairer = Pairing()
    pairs = [pairer.add(r, ordered, times) for r in robot]
    return frames, pairs


def _local_stats(frames):
    # Native-rate assessment has no robot/SSH dependency. Keep all invalid
    # frames in the denominator, including gaps too short to hit a robot row.
    local = np.array([f["ball_marker_m"] for f in frames if not f["reason"]])
    result = dict(total=len(frames), tracked=len(local),
                  rejected=dict(Counter(f["reason"] for f in frames if f["reason"])),
                  timestamp_sources=dict(Counter(f["pair_clock"] for f in frames)))
    if len(local):
        mean = local.mean(0)
        radii = np.linalg.norm(local-mean, axis=1)*1000
        result.update(mean_marker_m=mean.tolist(), rms_mm=float(np.linalg.norm(radii)/math.sqrt(len(local))),
                      max_mm=float(radii.max()), p95_mm=float(np.percentile(radii, 95)))
    return result


def analyze_folder(folder, emit=print):
    folder = Path(folder)
    meta = read_json(folder/"manifest.json")
    if meta.get("source") not in ("live", "simulation") or meta.get("kind") != "single_ball_validation_v1":
        raise ValueError("Expected a single-ball validation folder")
    frames, pairs = reconstruct(meta, read_lines(folder/"ots.jsonl"), read_lines(folder/"flange.jsonl"))
    if not pairs:
        raise ValueError("No flange packets in this session")
    report, series = analyze(pairs, meta["ots_from_robot"], meta["flange_from_marker"])
    report.update(source=meta["source"], handeye_status=meta["handeye_status"],
                  handeye_sha256=meta.get("handeye_sha256"), native_ots=_local_stats(frames),
                  tracking_limits_mm=dict(min_radius=MIN_RADIUS*1000, max_radius=MAX_RADIUS*1000,
                                          max_jump=MAX_STEP*1000, max_from_lock=MAX_FROM_SEED*1000),
                  timing=dict(max_skew_ms=MAX_PAIR_SKEW*1000, max_bracket_ms=MAX_READ_BRACKET*1000,
                              read_time="host midpoint around guest read, not controller exposure",
                              ots_clock="same-host QPC exposure where available, else receipt time"),
                  ball_is_tcp=False, physical_grasp_verified=False)
    session = folder/"session.json"
    report["session"] = read_json(session) if session.exists() else dict(outcome="interrupted_or_unknown")
    if meta["source"] == "live" and report["session"].get("outcome") != "stop_confirmed":
        report["warnings"].append("Interrupted or unconfirmed session. Check the controller locally.")
    if meta["handeye_status"] == "rejected":
        report["warnings"].append("Hand-eye rejected. Original transforms retained for diagnosis only.")
    if report["native_ots"]["timestamp_sources"].get("receipt"):
        report["warnings"].append("OTS receipt times used for some frames. Motion residuals include transport delay.")
    valid = [r for r in pairs if r["valid"]]
    if valid:
        report["timing"].update(median_abs_skew_ms=float(np.median([abs(x["skew_s"]) for x in valid])*1000),
                                median_read_bracket_ms=float(np.median([x["bracket_s"] for x in valid])*1000))
    write_json(folder/"report.json", report, replace=True)
    for filename, rows in (("pairs.jsonl", pairs), ("series.jsonl", series)):
        with (folder/filename).open("w", encoding="utf8") as output:
            output.writelines(map(line_json, rows))
    emit(f"{meta['source']} | {len(valid)}/{len(pairs)} valid pairs | {report['static_count']} holds "
         f"({report['fit_count']} fit, {report['validation_count']} held out)")
    if report["validation"]["rms_mm"] is not None:
        emit("Held-out ball prediction: RMS {rms_mm:.3f} mm, max {max_mm:.3f} mm".format(**report["validation"]))
    for warning in report["warnings"]:
        emit("WARNING: " + warning)
    emit(f"Report: {folder/'report.json'}")
    from .rizon_grasp_plots import render
    render(folder, report, series)
    emit(f"Overview: {folder/'index.html'}")
    return report
